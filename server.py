"""
FastAPI web server — REST API + Server-Sent Events for real-time UI.
"""

import json
import time
import numpy
import asyncio
from typing import AsyncIterator

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from bot_core import DB_PATH
from bot_core import (
    init_db, get_portfolio, get_recent_bets, get_recent_logs,
    get_price_history, get_btc_price
)
from bot_engine import (
    get_state, start_bot, stop_bot, set_mode, STATE
)

app = FastAPI(title="Polymarket BTC Bot")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

init_db()


# ─── Pydantic models ─────────────────────────────────────────────────────────

class StartRequest(BaseModel):
    mode: str = "safe"

class ModeRequest(BaseModel):
    mode: str


#--- Sanitize------------------------------------------------------------------
def sanitize_data(obj):
    if isinstance(obj, dict):
        return {k: sanitize_data(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [sanitize_data(i) for i in obj]
    if isinstance(obj, bytes):
        return obj.decode("utf-8", errors="replace")
    if isinstance(obj, (numpy.integer,)):
        return int(obj)
    if isinstance(obj, (numpy.floating,)):
        return float(obj)
    if isinstance(obj, numpy.ndarray):
        return obj.tolist()
    if isinstance(obj, (int, float, str, bool, type(None))):
        return obj
    return str(obj)
# ─── REST endpoints ──────────────────────────────────────────────────────────

@app.get("/api/state")
def api_state():
    state = get_state()
    portfolio = get_portfolio()
    return {"state": state, "portfolio": portfolio}


@app.get("/api/bets")
def api_bets(limit: int = 50):
    return get_recent_bets(limit)


@app.get("/api/logs")
def api_logs(limit: int = 30):
    return get_recent_logs(limit)


@app.get("/api/prices")
def api_prices(limit: int = 60):
    return get_price_history(limit)


@app.post("/api/start")
def api_start(req: StartRequest):
    ok = start_bot(req.mode)
    if not ok:
        raise HTTPException(400, "Bot already running")
    return {"ok": True, "mode": req.mode}


@app.post("/api/stop")
def api_stop():
    stop_bot()
    return {"ok": True}


@app.post("/api/mode")
def api_mode(req: ModeRequest):
    if req.mode not in ("safe", "aggressive", "degen"):
        raise HTTPException(400, "Invalid mode")
    set_mode(req.mode)
    return {"ok": True, "mode": req.mode}


@app.post("/api/config")
def api_config(min_confidence: float = None, snipe_seconds: int = None):
    from bot_engine import set_state
    updates = {}
    if min_confidence is not None:
        updates["min_confidence"] = max(0.05, min(0.95, min_confidence))
    if snipe_seconds is not None:
        updates["snipe_seconds"] = max(5, min(60, snipe_seconds))
    if updates:
        set_state(**updates)
    return {"ok": True, **updates}


# ─── SSE streaming endpoint ───────────────────────────────────────────────────

@app.get("/api/stream")
async def api_stream():
    async def event_gen() -> AsyncIterator[str]:
        last_tick = -1
        while True:
            await asyncio.sleep(0.5)
            try:
                state = get_state()
                tick = state.get("tick", 0)
                if tick == last_tick:
                    yield "event: ping\ndata: {}\n\n"
                    continue
                last_tick = tick

                portfolio = get_portfolio()
                recent_bets = get_recent_bets(5)
                recent_logs = get_recent_logs(5)

                # Inside api_stream's event_gen()
                payload = {
                    "state": state,
                    "portfolio": portfolio,
                    "recent_bets": recent_bets,
                    "recent_logs": recent_logs,
                    "ts": int(time.time()),
                }

                # Sanitize BEFORE dumping
                clean_payload = sanitize_data(payload)
                yield f"data: {json.dumps(clean_payload)}\n\n"
                
            except Exception as e:
                # Log the actual error to your terminal for debugging
                print(f"Stream error: {e}") 
                yield f"event: error\ndata: {json.dumps({'error': str(e)})}\n\n"

    return StreamingResponse(
        event_gen(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        }
    )

# ─── Serve frontend ───────────────────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse)
def serve_ui():
    with open("templates/index.html") as f:
        return f.read()

@app.post("/api/reset")
def api_reset():
    """Reset portfolio to $5. Clears all bets and logs."""
    import sqlite3, os
    stop_bot()
    db = DB_PATH
    con = sqlite3.connect(db)
    con.executescript("""
        DELETE FROM bets;
        DELETE FROM price_history;
        DELETE FROM bot_log;
        UPDATE portfolio SET balance=5.0, total_bets=0, wins=0, losses=0, pending=0, peak_balance=5.0 WHERE id=1;
    """)
    con.commit()
    con.close()
    from bot_engine import set_state
    set_state(running=False, status="idle", last_signal=None, btc_price=0.0, window_open_price=0.0)
    return {"ok": True}
