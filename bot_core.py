"""
Polymarket BTC Up/Down 5m Paper Trading Bot — Core
- Fetches real market data from Polymarket Gamma API
- Paper trades (no real money) with SQLite persistence
- Tracks bets until resolution and updates portfolio
- Falls back to simulated data if APIs unreachable
"""

import sqlite3
import time
import requests
import json
import math
import random
import threading
import logging
from datetime import datetime, timezone
from typing import Optional, Dict, Any, List

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
log = logging.getLogger("polybot")

GAMMA_API    = "https://gamma-api.polymarket.com"
CLOB_API     = "https://clob.polymarket.com"
BINANCE_API  = "https://api.binance.com/api/v3"
COINBASE_API = "https://api.coinbase.com/v2"
COINGECKO    = "https://api.coingecko.com/api/v3"

INITIAL_BALANCE = 5.0
TARGET_BALANCE  = 1000.0
DB_PATH         = "polybot.db"

_session = None
_session_lock = threading.Lock()


def _get_session():
    global _session
    with _session_lock:
        if _session is None:
            _session = requests.Session()
            _session.headers.update({
                "User-Agent": "Mozilla/5.0 (compatible; PolyBot/1.0)",
                "Accept": "application/json",
            })
        return _session


# ─── Database ──────────────────────────────────────────────────────────────────

def init_db():
    con = sqlite3.connect(DB_PATH)
    cur = con.cursor()
    cur.executescript("""
        CREATE TABLE IF NOT EXISTS portfolio (
            id INTEGER PRIMARY KEY CHECK (id = 1),
            balance REAL NOT NULL,
            total_bets INTEGER DEFAULT 0,
            wins INTEGER DEFAULT 0,
            losses INTEGER DEFAULT 0,
            pending INTEGER DEFAULT 0,
            peak_balance REAL DEFAULT 5.0,
            created_at TEXT
        );

        CREATE TABLE IF NOT EXISTS bets (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            window_ts INTEGER NOT NULL,
            market_slug TEXT,
            condition_id TEXT,
            yes_token_id TEXT,
            no_token_id TEXT,
            direction TEXT NOT NULL,
            bet_amount REAL NOT NULL,
            token_price REAL NOT NULL,
            shares REAL NOT NULL,
            potential_payout REAL NOT NULL,
            status TEXT DEFAULT 'PENDING',
            resolution TEXT,
            pnl REAL DEFAULT 0,
            confidence REAL DEFAULT 0,
            btc_open REAL,
            btc_close REAL,
            strategy_signals TEXT,
            created_at TEXT,
            resolved_at TEXT
        );

        CREATE TABLE IF NOT EXISTS price_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ts INTEGER NOT NULL,
            btc_price REAL NOT NULL,
            up_price REAL,
            down_price REAL
        );

        CREATE TABLE IF NOT EXISTS bot_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ts TEXT NOT NULL,
            level TEXT NOT NULL,
            message TEXT NOT NULL
        );
    """)

    cur.execute("SELECT COUNT(*) FROM portfolio")
    if cur.fetchone()[0] == 0:
        cur.execute(
            "INSERT INTO portfolio VALUES (1, ?, 0, 0, 0, 0, ?, ?)",
            (INITIAL_BALANCE, INITIAL_BALANCE, datetime.now(timezone.utc).isoformat())
        )
    con.commit()
    con.close()


def get_db():
    con = sqlite3.connect(DB_PATH)
    con.row_factory = sqlite3.Row
    return con


def get_portfolio() -> Dict:
    with get_db() as con:
        row = con.execute("SELECT * FROM portfolio WHERE id=1").fetchone()
        return dict(row)


def db_log(level: str, msg: str):
    with get_db() as con:
        con.execute("INSERT INTO bot_log(ts,level,message) VALUES(?,?,?)",
                    (datetime.now(timezone.utc).isoformat(), level, msg))
        con.commit()


# ─── Price feeds with multiple fallbacks ────────────────────────────────────────

_sim_btc = {"price": 105000.0, "last_update": 0}

def _get_sim_btc() -> float:
    """Geometric Brownian Motion BTC simulation — used when all real APIs fail."""
    now = time.time()
    elapsed = now - _sim_btc["last_update"]
    if elapsed > 0:
        dt = min(elapsed, 5.0)
        drift = 0.00001 * dt
        noise = random.gauss(0, 0.0005) * math.sqrt(dt)
        _sim_btc["price"] *= (1 + drift + noise)
        _sim_btc["price"]  = max(50000, min(200000, _sim_btc["price"]))
        _sim_btc["last_update"] = now
    return round(_sim_btc["price"], 2)


def get_btc_price() -> float:
    """Try multiple price sources; fall back to GBM simulation."""
    for fn in [_fetch_binance_price, _fetch_coingecko_price, _fetch_coinbase_price]:
        try:
            p = fn()
            if p and p > 0:
                _sim_btc["price"] = p   # keep sim synced with real price
                return p
        except Exception:
            pass
    return _get_sim_btc()


def _fetch_binance_price() -> float:
    r = _get_session().get(f"{BINANCE_API}/ticker/price",
                           params={"symbol": "BTCUSDT"}, timeout=5)
    return float(r.json()["price"]) if r.status_code == 200 else 0.0


def _fetch_coingecko_price() -> float:
    r = _get_session().get(f"{COINGECKO}/simple/price",
                           params={"ids": "bitcoin", "vs_currencies": "usd"}, timeout=6)
    return float(r.json()["bitcoin"]["usd"]) if r.status_code == 200 else 0.0


def _fetch_coinbase_price() -> float:
    r = _get_session().get(f"{COINBASE_API}/prices/BTC-USD/spot", timeout=6)
    return float(r.json()["data"]["amount"]) if r.status_code == 200 else 0.0


# FIX 1: get_btc_candles no longer returns None implicitly.
# The simulated fallback is restored (was commented out), so the function
# always returns a non-empty list regardless of API availability.
def get_btc_candles(interval: str = "1m", limit: int = 30) -> List[Dict]:
    """Fetch OHLCV candles from Binance; fall back to GBM simulation."""
    real = _fetch_binance_candles(interval, limit)
    if real:
        return real
    return _simulate_candles(limit)   # ← was accidentally commented out


def _fetch_binance_candles(interval: str = "1m", limit: int = 30) -> List[Dict]:
    try:
        r = _get_session().get(f"{BINANCE_API}/klines",
                               params={"symbol": "BTCUSDT", "interval": interval, "limit": limit},
                               timeout=8)
        if r.status_code == 200:
            return [{
                "open": float(c[1]), "high": float(c[2]),
                "low":  float(c[3]), "close": float(c[4]),
                "volume": float(c[5]), "ts": int(c[0])
            } for c in r.json()]
    except Exception:
        pass
    return []


def _simulate_candles(n: int) -> List[Dict]:
    """Generate synthetic 1-minute OHLCV candles via GBM."""
    base     = _sim_btc["price"]
    now_ts   = int(time.time() * 1000)
    price    = base * 0.995
    candles  = []
    for i in range(n):
        open_  = price
        change = random.gauss(0, 0.0008)
        close_ = open_ * (1 + change)
        high   = max(open_, close_) * (1 + abs(random.gauss(0, 0.0003)))
        low    = min(open_, close_) * (1 - abs(random.gauss(0, 0.0003)))
        vol    = random.uniform(50, 500)
        candles.append({
            "open": open_, "high": high, "low": low,
            "close": close_, "volume": vol,
            "ts": now_ts - (n - i) * 60_000
        })
        price = close_
    return candles


# ─── Polymarket API ─────────────────────────────────────────────────────────────

def get_btc_5m_market(window_ts: int) -> Optional[Dict]:
    """Fetch the active BTC up/down 5m event for a given window timestamp."""
    slug = f"btc-updown-5m-{window_ts}"
    try:
        r = _get_session().get(f"{GAMMA_API}/events", params={"slug": slug}, timeout=10)
        if r.status_code == 200:
            data = r.json()
            if data:
                return data[0] if isinstance(data, list) else data
    except Exception as e:
        log.debug(f"Gamma slug lookup failed: {e}")

    # Broad search fallback
    try:
        r = _get_session().get(f"{GAMMA_API}/markets",
                               params={"active": "true", "limit": 100}, timeout=10)
        if r.status_code == 200:
            markets = r.json()
            mlist = markets if isinstance(markets, list) else markets.get("markets", [])
            for m in mlist:
                q = (m.get("question") or m.get("title") or "").lower()
                s = m.get("slug", "")
                if "btc" in q and ("up or down" in q or "updown" in q):
                    if "5m" in q.lower() or "5m" in s.lower():
                        if str(window_ts) in q or str(window_ts) in s:
                            return {"markets": [m]}
    except Exception as e:
        log.debug(f"Gamma broad search failed: {e}")

    return None


def get_current_btc_5m_market():
    """Return (event_dict | None, window_ts) for the current 5m window."""
    now       = int(time.time())
    window_ts = now - (now % 300)

    for wts in [window_ts, window_ts - 300, window_ts + 300]:
        result = get_btc_5m_market(wts)
        if result:
            return result, wts

    try:
        r = _get_session().get(f"{GAMMA_API}/events",
                               params={"active": "true", "limit": 200}, timeout=10)
        if r.status_code == 200:
            for ev in (r.json() if isinstance(r.json(), list) else []):
                title = (ev.get("title") or ev.get("slug") or "").lower()
                if "btc" in title and "5m" in title and "up" in title:
                    return ev, window_ts
    except Exception as e:
        log.debug(f"Event search failed: {e}")

    return None, window_ts


def parse_market_prices(market_data: Dict) -> Dict:
    """Extract Up/Down token prices from a Gamma event/market dict."""
    result = {
        "up_price": 0.50, "down_price": 0.50,
        "condition_id": None, "yes_token_id": None,
        "no_token_id": None, "slug": ""
    }

    markets = market_data.get("markets", [])
    if not markets:
        markets = [market_data]

    for m in markets:
        result["slug"]         = m.get("slug") or result["slug"]
        result["condition_id"] = m.get("conditionId") or m.get("condition_id")

        op = m.get("outcomePrices")
        if op:
            try:
                prices = json.loads(op) if isinstance(op, str) else op
                prices = [float(p) for p in prices]
                if len(prices) >= 2:
                    result["up_price"]   = prices[0]
                    result["down_price"] = prices[1]
            except Exception:
                pass

        tokens = m.get("clobTokenIds") or m.get("tokens") or []
        if len(tokens) >= 2:
            result["yes_token_id"] = str(tokens[0])
            result["no_token_id"]  = str(tokens[1])

    return result


# ─── Rule-based strategy (backup / comparison) ─────────────────────────────────

def compute_strategy(candles: List[Dict], btc_price: float, window_open_price: float) -> Dict:
    """
    Composite weighted signal strategy (6 indicators).
    Returns dict with direction, confidence, score, signals.
    Used as a fallback when the ML model cannot produce a prediction.
    """
    if len(candles) < 3:
        return {"direction": "UP", "confidence": 0.10, "score": 0.0, "signals": {}}

    score   = 0.0
    signals = {}
    closes  = [c["close"] for c in candles]

    # 1. Window Delta (weight 5-7) — dominant
    if window_open_price and window_open_price > 0:
        pct = (btc_price - window_open_price) / window_open_price * 100
        w   = 7 if abs(pct) > 0.10 else 5 if abs(pct) > 0.02 else 3 if abs(pct) > 0.005 else 1
        score += w if pct >= 0 else -w
        signals["window_delta"] = {"value": round(pct, 5), "weight": w}

    # 2. Micro Momentum (weight 2)
    if len(candles) >= 2:
        c1, c2 = candles[-1], candles[-2]
        mom = (1 if c1["close"] >= c1["open"] else -1) + (1 if c2["close"] >= c2["open"] else -1)
        score += mom * 1.0
        signals["micro_momentum"] = {"value": mom, "weight": 2}

    # 3. Acceleration (weight 1.5)
    if len(candles) >= 3:
        c1, c2 = candles[-1], candles[-2]
        accel = (c1["close"] - c1["open"]) - (c2["close"] - c2["open"])
        if abs(accel) > 0:
            score += (1 if accel > 0 else -1) * 1.5
        signals["acceleration"] = {"value": round(accel, 2), "weight": 1.5}

    # 4. EMA 9/21 Crossover (weight 1)
    if len(closes) >= 21:
        ema9  = _ema(closes, 9)
        ema21 = _ema(closes, 21)
        sig   = 1 if ema9 > ema21 else -1
        score += sig
        signals["ema_crossover"] = {"ema9": round(ema9, 2), "ema21": round(ema21, 2), "signal": sig}

    # 5. RSI 14 (weight 1-2)
    if len(closes) >= 15:
        rsi  = _rsi(closes, 14)
        rsig = -2 if rsi > 75 else 2 if rsi < 25 else 0
        score += rsig
        signals["rsi"] = {"value": round(rsi, 1), "weight": abs(rsig)}

    # 6. Volume Surge (weight 1)
    vols = [c["volume"] for c in candles]
    if len(vols) >= 6:
        rv, pv = sum(vols[-3:]) / 3, sum(vols[-6:-3]) / 3
        if pv > 0 and rv / pv > 1.5:
            dir_sig = 1 if closes[-1] >= closes[-2] else -1
            score += dir_sig
            signals["volume_surge"] = {"ratio": round(rv / pv, 2)}

    confidence = min(abs(score) / 7.0, 1.0)
    direction  = "UP" if score >= 0 else "DOWN"

    return {
        "direction":  direction,
        "confidence": round(confidence, 4),
        "score":      round(score, 2),
        "signals":    signals,
    }


def _ema(prices: List[float], period: int) -> float:
    k = 2 / (period + 1)
    val = prices[0]
    for p in prices[1:]:
        val = p * k + val * (1 - k)
    return val


def _rsi(prices: List[float], period: int = 14) -> float:
    deltas = [prices[i] - prices[i - 1] for i in range(1, len(prices))]
    gains  = [d for d in deltas if d > 0]
    losses = [-d for d in deltas if d < 0]
    ag = sum(gains[-period:])  / period if gains  else 0.0
    al = sum(losses[-period:]) / period if losses else 1.0
    return 100 - (100 / (1 + (ag / al if al > 0 else 100)))


# ─── Bet Sizing ─────────────────────────────────────────────────────────────────

MODE_CONFIG = {
    "safe":       {"max_fraction": 0.25, "min_confidence": 0.57},
    "aggressive": {"max_fraction": 0.50, "min_confidence": 0.53},
    "degen":      {"max_fraction": 0.95, "min_confidence": 0.50},
}


def compute_bet_size(
    balance: float,
    confidence: float,
    mode: str = "safe",
    initial_bankroll: float = INITIAL_BALANCE,
) -> float:
    """Size bets by trading mode and model confidence."""
    try:
        initial_bankroll = float(initial_bankroll)
    except (TypeError, ValueError):
        initial_bankroll = INITIAL_BALANCE

    cfg = MODE_CONFIG.get((mode or "safe").lower(), MODE_CONFIG["safe"])
    if confidence < cfg["min_confidence"]:
        return 0.0

    edge = confidence - 0.50
    scaling = min(max(edge * 10, 0.0), 1.0)
    if scaling <= 0:
        return 0.0

    # Cap by mode fraction of balance; scale up with confidence edge
    cap = balance * cfg["max_fraction"]
    risk_floor = initial_bankroll * 0.02 * scaling
    bet_size = min(max(cap * scaling, risk_floor), cap)
    return round(min(bet_size, balance), 2)

# ─── Bet Lifecycle ──────────────────────────────────────────────────────────────

def place_paper_bet(window_ts: int, direction: str, bet_amount: float,
                    token_price: float, market_info: Dict, strategy: Dict,
                    btc_open: float) -> int:
    shares           = round(bet_amount / token_price, 4) if token_price > 0 else 0
    potential_payout = round(shares * 1.0, 4)

    with get_db() as con:
        cur = con.execute("""
            INSERT INTO bets
            (window_ts, market_slug, condition_id, yes_token_id, no_token_id,
             direction, bet_amount, token_price, shares, potential_payout,
             status, confidence, btc_open, strategy_signals, created_at)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
        """, (
            window_ts,
            market_info.get("slug", f"btc-updown-5m-{window_ts}"),
            market_info.get("condition_id"),
            market_info.get("yes_token_id"),
            market_info.get("no_token_id"),
            direction, bet_amount, token_price, shares, potential_payout,
            "PENDING",
            strategy.get("confidence", 0),
            btc_open,
            json.dumps(strategy.get("signals", {})),
            datetime.now(timezone.utc).isoformat()
        ))
        bet_id = cur.lastrowid
        con.execute(
            "UPDATE portfolio SET balance=balance-?, pending=pending+1, total_bets=total_bets+1 WHERE id=1",
            (bet_amount,)
        )
        con.commit()
    return bet_id


def resolve_bet(bet_id: int, resolution: str, btc_close: float):
    with get_db() as con:
        bet = dict(con.execute("SELECT * FROM bets WHERE id=?", (bet_id,)).fetchone())

    won    = (bet["direction"] == resolution)
    payout = bet["potential_payout"] if won else 0.0
    pnl    = (bet["potential_payout"] - bet["bet_amount"]) if won else -bet["bet_amount"]

    with get_db() as con:
        con.execute("""
            UPDATE bets SET status=?, resolution=?, pnl=?, btc_close=?, resolved_at=? WHERE id=?
        """, ("WON" if won else "LOST", resolution, round(pnl, 4), btc_close,
              datetime.now(timezone.utc).isoformat(), bet_id))
        con.execute("""
            UPDATE portfolio SET
                balance      = balance + ?,
                wins         = wins + ?,
                losses       = losses + ?,
                pending      = MAX(0, pending - 1),
                peak_balance = MAX(peak_balance, balance + ?)
            WHERE id = 1
        """, (payout, 1 if won else 0, 0 if won else 1, payout))
        con.commit()

    return won, pnl


def get_recent_bets(limit: int = 50) -> List[Dict]:
    with get_db() as con:
        rows = con.execute("SELECT * FROM bets ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        return [dict(r) for r in rows]


def get_recent_logs(limit: int = 30) -> List[Dict]:
    with get_db() as con:
        rows = con.execute("SELECT * FROM bot_log ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        return [dict(r) for r in rows]


def get_price_history(limit: int = 60) -> List[Dict]:
    with get_db() as con:
        rows = con.execute("SELECT * FROM price_history ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        return [dict(r) for r in reversed(rows)]


def record_price(btc: float, up: float = None, down: float = None):
    with get_db() as con:
        con.execute("INSERT INTO price_history(ts,btc_price,up_price,down_price) VALUES(?,?,?,?)",
                    (int(time.time()), btc, up, down))
        con.commit()
