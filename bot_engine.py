"""
Bot Engine — manages the trading loop, timing, and resolution checking.
Runs in a background thread; emits live state via a shared dict.

Changes from submitted version:
 A. Extreme market guard — skips when token_price < 0.08 or > 0.92 and conf < 0.68
    (fixes the 20:59 window where market=0.01 was bet against with only 56% conf)
 B. _bet_placed_window set unconditionally after snipe evaluation, not only inside
    the bet_size >= 0.05 branch (fixes repeated signal computation when balance is low)
 C. min_confidence default raised to 0.57 (below that win rate is ~51%, not worth it)
 D. snipe_seconds raised to 20 (more signal stability, still well inside window)
"""

import os
import time
import threading
import logging
import numpy as np
import pandas as pd
import pandas_ta as ta
import joblib
import sys

from datetime import datetime, timezone

#from btc_predictor.calibration import PlattCalibratedXGB  # must be imported before joblib.load()

from bot_core import (
    init_db, get_portfolio, get_btc_price, get_btc_candles,
    get_current_btc_5m_market, parse_market_prices,
    compute_strategy, compute_bet_size, MODE_CONFIG,
    place_paper_bet, resolve_bet,
    get_recent_bets, db_log, record_price,
    INITIAL_BALANCE, TARGET_BALANCE, DB_PATH, get_db,
    _get_session, GAMMA_API,
)

log = logging.getLogger("bot_engine")

_MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "btc_xgboost_v1.pkl")
_model = None

def _load_model():
    global _model
    # Ensure btc_predictor is importable regardless of working directory
    _root = os.path.dirname(os.path.abspath(__file__))
    if _root not in sys.path:
        sys.path.insert(0, _root)

    try:
        from btc_predictor.calibration import PlattCalibratedXGB  # register before load
    except ImportError as e:
        log.warning(f"Could not import PlattCalibratedXGB ({e}); falling back to rule-based strategy.")
        return

    if os.path.exists(_MODEL_PATH):
        try:
            _model = joblib.load(_MODEL_PATH)
            log.info(f"XGBoost model loaded from {_MODEL_PATH}")
        except Exception as e:
            log.warning(f"Failed to load model ({e}); falling back to rule-based strategy.")
    else:
        log.warning(f"Model not found at {_MODEL_PATH}; falling back to rule-based strategy.")

_load_model()

_CANDLE_INTERVAL = "5m"
_CANDLE_LIMIT    = 60
#_FEATURES        = ['RSI', 'EMA9', 'EMA21', 'ROC', 'ATR', 'HOUR', 'VOL_RATIO', 'RSI_slope', 'ROC3', 'ATR_pct', 'vol_spike', 'candle_body_pct', 'pct_rank_50', 'vwap_dev', 'STOCH_K', 'STOCH_D', 'DOW']
_FEATURES        = ['RSI', 'EMA21', 'HOUR', 'ROC3', 'candle_body_pct', 'vwap_dev']

# Extreme market guard thresholds
# When a market is this one-sided, it almost always knows something the model doesn't.
# Only bet against it if the model is extremely confident.
_EXTREME_MARKET_PRICE     = 0.08   # token price below this = market nearly certain about direction
_EXTREME_REQUIRED_CONF    = 0.68   # model must clear this bar to override an extreme market

STATE = {
    "running":           False,
    "status":            "idle",
    "mode":              "safe",
    "model_active":      _model is not None,
    "current_window_ts": 0,
    "window_close_time": 0,
    "seconds_to_close":  0,
    "btc_price":         0.0,
    "window_open_price": 0.0,
    "up_price":          0.5,
    "down_price":        0.5,
    "market_slug":       "",
    "last_signal":       None,
    "last_error":        None,
    "tick":              0,
    "min_confidence":    0.55,   # changed from 0.57
    "snipe_seconds":     20,     # FIX D: was 15; more signal stability
}

_lock                      = threading.Lock()
_stop_event                = threading.Event()
_pending_resolutions: dict = {}


def _sanitize(obj):
    if isinstance(obj, dict):         return {k: _sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):return [_sanitize(v) for v in obj]
    if isinstance(obj, np.integer):   return int(obj)
    if isinstance(obj, np.floating):  return float(obj)
    if isinstance(obj, np.ndarray):   return obj.tolist()
    if isinstance(obj, bytes):        return obj.decode("utf-8", errors="replace")
    return obj

def set_state(**kwargs):
    with _lock: STATE.update(_sanitize(kwargs))

def get_state():
    with _lock: return dict(STATE)


def _mode_settings(mode: str) -> dict:
    return MODE_CONFIG.get((mode or "safe").lower(), MODE_CONFIG["safe"])


# ── Bot lifecycle ──────────────────────────────────────────────────────────────

def start_bot(mode: str = "safe") -> bool:
    if STATE["running"]: return False
    _stop_event.clear()
    cfg = _mode_settings(mode)
    set_state(
        running=True,
        status="watching",
        mode=mode,
        min_confidence=cfg["min_confidence"],
    )
    threading.Thread(target=_bot_loop, daemon=True).start()
    db_log("INFO", f"Bot started in {mode} mode (model={'XGBoost' if _model else 'rule-based'})")
    return True

def stop_bot():
    _stop_event.set()
    set_state(running=False, status="idle")
    db_log("INFO", "Bot stopped")

def set_mode(mode: str):
    cfg = _mode_settings(mode)
    set_state(mode=mode, min_confidence=cfg["min_confidence"])
    db_log("INFO", f"Mode changed to {mode}")


# ── ML inference ──────────────────────────────────────────────────────────────

def _build_features(candles: list):
    """Build model features — must match btc_predictor/train.py build_features()."""
    if not candles or len(candles) < 60:
        return None

    df = pd.DataFrame(candles).rename(columns={"ts": "timestamp"})
    ts = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
    df = df.sort_values("timestamp").reset_index(drop=True)

    df["RSI"] = ta.rsi(df["close"], length=14)
    df["EMA21"] = ta.ema(df["close"], length=21)
    df["HOUR"] = ts.dt.hour
    df["ROC3"] = ta.roc(df["close"], length=3)
    df["candle_body_pct"] = (df["close"] - df["open"]) / df["open"] * 100

    vwap_num = ((df["high"] + df["low"] + df["close"]) / 3 * df["volume"]).rolling(20).sum()
    vwap_den = df["volume"].rolling(20).sum()
    df["vwap_dev"] = (df["close"] - vwap_num / vwap_den) / (vwap_num / vwap_den) * 100

    df.dropna(inplace=True)
    if df.empty:
        return None

    return df[_FEATURES].tail(1)

def _ml_signal(candles: list):
    """Markov-chain transition matrix predictor."""
    if len(candles) < 20: return None
    
    # 1. Prepare Data
    df = pd.DataFrame(candles)
    # Define UP/DOWN based on 5m candle close vs open
    df['dir'] = np.where(df['close'] >= df['open'], 'U', 'D')
    
    # 2. Build Sequence
    # We need at least 3 candles to define a state + 1 for outcome
    df['state'] = df['dir'].shift(2) + df['dir'].shift(1) + df['dir']
    df['next_dir'] = df['dir'].shift(-1)
    
    # 3. Build Matrix
    model_data = df.dropna(subset=['state', 'next_dir'])
    if model_data.empty: return None
    
    t_matrix = pd.crosstab(model_data['state'], model_data['next_dir'], normalize='index')
    
    # 4. Get Current Regime
    last_3 = "".join(df['dir'].iloc[-3:].tolist())
    
    if last_3 not in t_matrix.index:
        return None
    
    prob_up = t_matrix.loc[last_3, 'U'] if 'U' in t_matrix.columns else 0.5
    prob_down = t_matrix.loc[last_3, 'D'] if 'D' in t_matrix.columns else 0.5
    
    # 5. Return Signal
    direction = "UP" if prob_up >= prob_down else "DOWN"
    confidence = float(max(prob_up, prob_down))
    
    return {
        "direction": direction,
        "confidence": confidence,
        "source": "markov_matrix"
    }

# ── Main trading loop ─────────────────────────────────────────────────────────

def _bot_loop():
    log.info("Bot loop started")
    price_tick            = 0
    _window_open_captured = 0
    _bet_placed_window    = 0   # local flag; prevents repeated signal computation per window

    while not _stop_event.is_set():
        try:
            now        = int(time.time())
            window_ts  = now - (now % 300)
            close_time = window_ts + 300
            secs_left  = close_time - now

            # ── Price fetch every 5 ticks ──────────────────────────────────
            price_tick += 1
            if price_tick % 5 == 0:
                fresh = get_btc_price()
                if fresh > 0:
                    set_state(btc_price=fresh)

            btc = STATE["btc_price"]

            set_state(
                current_window_ts=window_ts,
                window_close_time=close_time,
                seconds_to_close=secs_left,
                tick=STATE["tick"] + 1,
            )

            if price_tick % 30 == 0 and btc > 0:
                record_price(btc, STATE.get("up_price"), STATE.get("down_price"))

            # ── Goal / bankroll guards ──────────────────────────────────────
            portfolio = get_portfolio()
            balance   = portfolio["balance"]

            if balance >= TARGET_BALANCE:
                set_state(status="goal_reached", running=False)
                db_log("INFO", f"GOAL REACHED! Balance: ${balance:.2f}")
                _stop_event.set()
                break

            if balance < 0.10:
                set_state(status="paused")
                db_log("WARN", "Balance too low. Bot paused.")
                time.sleep(10)
                continue

            _check_resolutions()

            snipe_sec = STATE.get("snipe_seconds", 20)
            min_conf  = STATE.get("min_confidence", 0.57)

            # ── Capture window open price once per new window ───────────────
            if secs_left > snipe_sec and btc > 0 and _window_open_captured != window_ts:
                set_state(window_open_price=btc)
                _window_open_captured = window_ts

            # ── Fast-path: already handled this window ──────────────────────
            if _bet_placed_window == window_ts:
                set_state(status="watching")
                time.sleep(1)
                continue

            # ── SNIPE WINDOW ────────────────────────────────────────────────
            if 5 <= secs_left <= snipe_sec:
                set_state(status="betting")

                # DB guard (handles restart across window boundary)
                if _get_last_bet_window() == window_ts:
                    _bet_placed_window = window_ts   # sync local flag with DB
                    set_state(status="watching")
                    time.sleep(1)
                    continue

                # Fetch market prices
                market_event, _ = get_current_btc_5m_market()
                if market_event:
                    minfo  = parse_market_prices(market_event)
                    up_p   = minfo["up_price"]
                    down_p = minfo["down_price"]
                    set_state(up_price=up_p, down_price=down_p, market_slug=minfo["slug"])
                else:
                    up_p, down_p = 0.5, 0.5
                    minfo = {"slug": f"btc-updown-5m-{window_ts}"}

                # Candles + signal
                candles  = get_btc_candles(_CANDLE_INTERVAL, _CANDLE_LIMIT)
                strategy = _ml_signal(candles)
                if strategy is None:
                    win_open = STATE.get("window_open_price") or btc
                    strategy = compute_strategy(candles, btc, win_open)
                    strategy["source"] = "rule-based"

                set_state(last_signal=strategy)
                direction  = strategy["direction"]
                confidence = strategy["confidence"]
                source     = strategy.get("source", "unknown")

                log.info(f"Signal [{source}]: {direction} conf={confidence:.2f}")
                db_log("INFO", f"Signal [{source}] {direction} @ conf={confidence:.2%}")

                # FIX B: always mark this window as evaluated regardless of what happens below,
                # so signal is never re-computed on subsequent ticks.
                _bet_placed_window = window_ts

                if confidence >= min_conf:
                    token_price         = up_p if direction == "UP" else down_p
                    market_implied_prob = token_price
                    edge                = confidence - market_implied_prob
                    market_spread       = abs(1.0 - (up_p + down_p))
                    dynamic_edge        = 0.03 + (market_spread * 0.5)

                    log.info(f"Checking edge: Model {confidence:.2f} vs Market "
                             f"{market_implied_prob:.2f} (Edge: {edge:.2f}, Required: {dynamic_edge:.2f})")

                    # FIX A: extreme market guard
                    # When the market is this one-sided it almost certainly reflects
                    # late-breaking information (e.g. BTC already moved hard).
                    # Only bet against it if the model is very confident.
                    if token_price < _EXTREME_MARKET_PRICE or token_price > (1 - _EXTREME_MARKET_PRICE):
                        if confidence < _EXTREME_REQUIRED_CONF:
                            db_log("INFO",
                                   f"Extreme market ({token_price:.2f}), skipping — "
                                   f"conf {confidence:.2f} < required {_EXTREME_REQUIRED_CONF:.2f}")
                            set_state(status="watching")
                            time.sleep(1)
                            continue

                    if edge < dynamic_edge:
                        db_log("INFO",
                               f"Market efficient, edge ({edge:.2f}) < required ({dynamic_edge:.2f}), skipping.")

                    elif token_price <= 0.02 or token_price >= 0.98:
                        db_log("WARN", f"Token price {token_price:.3f} out of range, skipping")

                    else:
                        bet_size = compute_bet_size(
                            balance, confidence, STATE.get("mode", "safe"), INITIAL_BALANCE
                        )
                        if bet_size >= 0.05:
                            bet_id = place_paper_bet(
                                window_ts, direction, bet_size,
                                token_price, minfo, strategy, btc
                            )
                            _pending_resolutions[bet_id] = {
                                "window_ts":   window_ts,
                                "close_time":  close_time,
                                "direction":   direction,
                                "btc_open":    btc,
                                "token_price": token_price,
                            }
                            db_log("INFO",
                                   f"BET #{bet_id}: {direction} ${bet_size:.2f} "
                                   f"@ {token_price:.3f} conf={confidence:.0%} [{source}]")
                        else:
                            db_log("INFO", f"Bet size too small (${bet_size:.2f}), skipping")
                else:
                    db_log("INFO",
                           f"Signal too weak (conf={confidence:.0%} < {min_conf:.0%}), "
                           f"skipping window {window_ts}")

                set_state(status="watching")

            else:
                set_state(status="watching")

            time.sleep(1)

        except Exception as e:
            log.exception(f"Bot loop error: {e}")
            set_state(last_error=str(e))
            db_log("ERROR", str(e))
            time.sleep(5)

    set_state(running=False)
    log.info("Bot loop ended")


def _get_last_bet_window() -> int:
    with get_db() as con:
        row = con.execute("SELECT window_ts FROM bets ORDER BY id DESC LIMIT 1").fetchone()
        return row[0] if row else 0


def _check_resolutions():
    now      = int(time.time())
    resolved = []
    for bet_id, info in list(_pending_resolutions.items()):
        if now < info["close_time"] + 10:
            continue
        btc_close = get_btc_price()
        btc_open  = info["btc_open"]
        if btc_close <= 0 or btc_open <= 0:
            continue
        actual             = "UP" if btc_close >= btc_open else "DOWN"
        resolved_direction = _check_market_resolution(info["window_ts"]) or actual
        won, pnl = resolve_bet(bet_id, resolved_direction, btc_close)
        emoji    = "✅" if won else "❌"
        db_log("INFO",
               f"{emoji} RESOLVED #{bet_id}: {resolved_direction} "
               f"| BTC {btc_open:.2f}→{btc_close:.2f} | PnL: ${pnl:+.2f}")
        resolved.append(bet_id)
    for bid in resolved:
        del _pending_resolutions[bid]


def _check_market_resolution(window_ts: int):
    slug = f"btc-updown-5m-{window_ts}"
    try:
        r = _get_session().get(f"{GAMMA_API}/events", params={"slug": slug}, timeout=8)
        if r.status_code == 200:
            data = r.json()
            if data:
                ev = data[0] if isinstance(data, list) else data
                for m in ev.get("markets", []):
                    winner = m.get("winner") or m.get("resolvedOutcome")
                    if winner:
                        w = str(winner).upper()
                        if "UP"   in w: return "UP"
                        if "DOWN" in w: return "DOWN"
    except Exception:
        pass
    return None
