#!/usr/bin/env python3
"""
Polymarket BTC Up/Down 5m Paper Trading Bot
==========================================
Start with: python run.py
Then open:  http://localhost:8000
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import uvicorn
from bot_core import init_db

if __name__ == "__main__":
    print("""
╔══════════════════════════════════════════════════════════╗
║        POLYBOT — BTC Up/Down 5m Paper Trader            ║
║  Paper trading bot — no real money at risk              ║
║                                                          ║
║  Open http://localhost:8000 in your browser             ║
╚══════════════════════════════════════════════════════════╝
""")
    init_db()
    uvicorn.run(
        "server:app",
        host="0.0.0.0",
        port=8000,
        reload=False,
        log_level="warning"
    )
