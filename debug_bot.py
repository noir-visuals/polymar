"""One-shot debug: candles, ML signal, and edge gates."""
from bot_core import get_btc_candles, get_current_btc_5m_market, compute_strategy, get_btc_price
from bot_engine import _ml_signal, get_state


def debug_cycle():
    print("--- Starting Debug Cycle ---")

    candles = get_btc_candles("5m", 100)
    if not candles or len(candles) < 60:
        print(f"[FAIL] Not enough candles ({len(candles) if candles else 0}/60).")
        return

    try:
        strategy = _ml_signal(candles)
        print(f"[INFO] _ml_signal returned: {strategy}")
    except Exception as e:
        print(f"[ERROR] _ml_signal crashed: {e}")
        return

    if strategy is None:
        btc = get_btc_price()
        state = get_state()
        win_open = state.get("window_open_price") or btc
        strategy = compute_strategy(candles, btc, win_open)
        strategy["source"] = "rule-based"
        print(f"[INFO] rule-based fallback: {strategy}")

    market_event, _ = get_current_btc_5m_market()
    up_p, down_p = (0.55, 0.40) if market_event else (0.5, 0.5)

    conf = strategy.get("confidence", 0)
    direction = strategy.get("direction", "NONE")
    min_conf = get_state().get("min_confidence", 0.57)

    print(f"[CHECK] Confidence: {conf:.2f} >= Min: {min_conf} ? -> {conf >= min_conf}")

    if conf >= min_conf:
        token_price = up_p if direction == "UP" else down_p
        market_spread = abs(1.0 - (up_p + down_p))
        dynamic_edge = 0.03 + (market_spread * 0.5)
        edge = conf - token_price
        print(f"[CHECK] Edge: {edge:.2f} >= Dynamic Edge: {dynamic_edge:.2f} ? -> {edge >= dynamic_edge}")
        print(f"[DEBUG] token_price: {token_price}, market_spread: {market_spread}")
    else:
        print("[SKIP] Confidence too low.")


if __name__ == "__main__":
    debug_cycle()
