import time
from bot_core import get_btc_candles, get_btc_price, get_current_btc_5m_market, parse_market_prices
from bot_engine import _ml_signal

def monitor_live():
    print(f"{'='*60}")
    print(f"LIVE BTC PREDICTOR MONITOR - {time.strftime('%H:%M:%S')}")
    print(f"{'='*60}")

    # 1. Fetch Real Data
    candles = get_btc_candles("5m", 50)
    btc_price = get_btc_price()
    market_event, window_ts = get_current_btc_5m_market()
    
    if not market_event:
        print("[!] No active Polymarket event found for this window.")
        return

    # 2. Extract Prices & Prediction
    m_prices = parse_market_prices(market_event)
    prediction = _ml_signal(candles)
    if prediction is None:
        print("[!] No ML prediction (model missing or insufficient candles).")
        return

    # 3. Calculate Real-Time Edge
    pred_dir = prediction.get("direction")
    pred_conf = prediction.get("confidence", 0)
    
    # Market price for the outcome predicted
    market_price = m_prices["up_price"] if pred_dir == "UP" else m_prices["down_price"]
    edge = pred_conf - market_price
    
    # 4. Display Results
    print(f"BTC Price: ${btc_price:,.2f}")
    print(f"Market   : {m_prices['slug']}")
    print(f"Prediction: {pred_dir} (Conf: {pred_conf:.4f})")
    print(f"Mkt Price : {market_price:.4f} (Up: {m_prices['up_price']}, Down: {m_prices['down_price']})")
    print(f"Model Edge: {edge:.4f}")
    
    # 5. Logic Assessment
    if edge > 0.03: # Your threshold
        print(">>> [SIGNAL] ENTRY TRIGGERED <<<")
    else:
        print(">>> [WAIT] No edge currently present. <<<")

if __name__ == "__main__":
    while True:
        try:
            monitor_live()
        except Exception as e:
            print(f"[ERROR] Monitor failure: {e}")
        time.sleep(30) # Refresh every 30 seconds