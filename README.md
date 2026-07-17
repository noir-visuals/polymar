7# POLYBOT — Polymarket BTC Up/Down 5m Paper Trader

A paper trading bot that watches Polymarket's BTC Up/Down 5-minute binary markets,
uses technical analysis to predict direction, and paper-bets to grow $5 → $1,000.

## Quick Start

```bash
pip install -r requirements.txt
python run.py
# Open http://localhost:8000
```

## How It Works

Every 5 minutes, Polymarket opens a new market: "Will BTC be higher or lower at close?"
The bot:
1. Fetches real BTC price from Binance (falls back to CoinGecko → Coinbase → simulation)
2. Fetches live Up/Down token prices from Polymarket Gamma API
3. Runs a 6-indicator composite strategy at T-15s before window close
4. Places a paper bet, stored in SQLite
5. Resolves the bet after close using Polymarket resolution or BTC price delta
6. Updates portfolio balance

## Strategy Indicators

| Indicator        | Weight | Description                                  |
|-----------------|--------|----------------------------------------------|
| Window Delta    | 5-7    | BTC % change vs window open (dominant)       |
| Micro Momentum  | 2      | Last 2 candle directions                     |
| Acceleration    | 1.5    | Is momentum building or fading?              |
| EMA 9/21 Cross  | 1      | Short-term trend direction                   |
| RSI 14          | 1-2    | Overbought/oversold extremes                 |
| Volume Surge    | 1      | Confirms direction on high volume            |

## Trading Modes

- **SAFE**: 25% max per bet, 25% confidence threshold
- **AGGRESSIVE**: 50% max per bet, lower threshold  
- **DEGEN**: 95% all-in every trade

## Files

```
polybot/
├── run.py          # Entry point
├── server.py       # FastAPI web server + SSE streaming
├── bot_engine.py   # Trading loop, timing, resolution
├── bot_core.py     # DB, APIs, strategy, bet lifecycle
├── templates/
│   └── index.html  # Real-time dashboard UI
└── polybot.db      # SQLite database (auto-created)
```

## Notes

- Paper trading only — no real money involved
- Polymarket API may require VPN in some regions
- Falls back to BTC price simulation if all APIs are blocked
- Reset portfolio via UI → Reset button or delete `polybot.db`

-ayman
