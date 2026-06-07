"""
BTC 5m OHLCV data collector
============================
Downloads historical 5-minute candles from Binance and saves them as a
Parquet file ready for the training script.

Usage
-----
    python data_collector.py                  # fresh download, all history
    python data_collector.py --append         # top-up from last saved row to now
    python data_collector.py --days 90        # only last 90 days
    python data_collector.py --out custom.parquet

Design notes
------------
- Binance /klines returns max 1000 rows per request.  We page backwards in
  time (or forward if --append) until we either hit the start date or get an
  empty response.
- Deduplicates on open_time so repeated runs are safe.
- Validates each batch: drops rows where high < low, volume < 0, or any OHLC
  field is zero.  These occasionally appear at the boundary of exchange halts.
- Rate-limit: 1 200ms pause between requests (Binance allows ~1 200 req/min on
  the spot klines endpoint without an API key; we stay well under that).
- No API key required for public klines.
"""

import argparse
import os
import time
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from datetime import datetime, timezone, timedelta

import requests
import pandas as pd

from btc_predictor.targets import add_target

BINANCE_URL  = "https://api.binance.com/api/v3/klines"
SYMBOL       = "BTCUSDT"
INTERVAL     = "5m"
ROWS_PER_REQ = 1000
REQUEST_PAUSE = 0.22          # seconds between requests
OUTPUT_FILE  = Path(__file__).parent / "btc_5m_data.parquet"


def _fetch_batch(start_ms: int, end_ms: int) -> pd.DataFrame:
    """Fetch one batch of up to 1000 candles between start_ms and end_ms."""
    params = {
        "symbol":    SYMBOL,
        "interval":  INTERVAL,
        "startTime": start_ms,
        "endTime":   end_ms,
        "limit":     ROWS_PER_REQ,
    }
    for attempt in range(4):
        try:
            r = requests.get(BINANCE_URL, params=params, timeout=15)
            r.raise_for_status()
            raw = r.json()
            if not raw:
                return pd.DataFrame()
            df = pd.DataFrame(raw, columns=[
                "open_time","open","high","low","close","volume",
                "close_time","quote_vol","n_trades",
                "taker_buy_base","taker_buy_quote","ignore"
            ])
            df = df[["open_time","open","high","low","close","volume","n_trades"]].copy()
            df.columns = ["timestamp","open","high","low","close","volume","trades"]
            df = df.astype({
                "timestamp": "int64",
                "open": "float64", "high": "float64",
                "low": "float64",  "close": "float64",
                "volume": "float64", "trades": "int64",
            })
            # Validate rows
            df = df[(df["high"] >= df["low"]) &
                    (df["volume"] >= 0) &
                    (df[["open","high","low","close"]].gt(0).all(axis=1))]
            return df
        except requests.exceptions.RequestException as e:
            wait = 2 ** attempt
            print(f"  Request failed ({e}), retrying in {wait}s…", flush=True)
            time.sleep(wait)
    print("  Giving up after 4 attempts.", flush=True)
    return pd.DataFrame()


def download(start_dt: datetime, end_dt: datetime) -> pd.DataFrame:
    """Download all 5m candles between start_dt and end_dt."""
    start_ms = int(start_dt.timestamp() * 1000)
    end_ms   = int(end_dt.timestamp()   * 1000)
    window_ms = ROWS_PER_REQ * 5 * 60 * 1000  # 1000 candles × 5 min

    batches = []
    cursor  = start_ms
    total   = 0

    print(f"Downloading {SYMBOL} {INTERVAL} from {start_dt:%Y-%m-%d} to {end_dt:%Y-%m-%d}")

    while cursor < end_ms:
        batch_end = min(cursor + window_ms, end_ms)
        batch = _fetch_batch(cursor, batch_end)
        if batch.empty:
            break
        batches.append(batch)
        total += len(batch)
        last_ts = pd.to_datetime(batch["timestamp"].max(), unit="ms", utc=True)
        print(f"  …{total:,} rows, up to {last_ts:%Y-%m-%d %H:%M} UTC", end="\r", flush=True)
        cursor = int(batch["timestamp"].max()) + 1
        time.sleep(REQUEST_PAUSE)

    print(f"\nDownloaded {total:,} rows total.", flush=True)
    if not batches:
        return pd.DataFrame()
    return pd.concat(batches, ignore_index=True)


def load_existing(path: Path) -> pd.DataFrame:
    if path.exists():
        df = pd.read_parquet(path)
        print(f"Loaded {len(df):,} existing rows from {path}", flush=True)
        return df
    return pd.DataFrame()


def main():
    parser = argparse.ArgumentParser(description="Download BTC 5m OHLCV data from Binance")
    parser.add_argument("--days",   type=int, default=0,
                        help="Download only the last N days (0 = all available history)")
    parser.add_argument("--append", action="store_true",
                        help="Top-up existing file from its last row to now")
    parser.add_argument("--out",    type=Path, default=OUTPUT_FILE,
                        help="Output parquet path")
    args = parser.parse_args()

    now = datetime.now(timezone.utc)

    existing = load_existing(args.out)

    if args.append and not existing.empty:
        # Start from the day after the last saved timestamp
        last_ts  = pd.to_datetime(existing["timestamp"].max(), unit="ms", utc=True)
        start_dt = last_ts + timedelta(minutes=5)
        print(f"Appending from {start_dt:%Y-%m-%d %H:%M} UTC", flush=True)
    elif args.days > 0:
        start_dt = now - timedelta(days=args.days)
    else:
        # Binance BTC/USDT spot data starts ~2017-08-17
        start_dt = datetime(2017, 8, 17, tzinfo=timezone.utc)

    end_dt = now - timedelta(minutes=5)  # exclude the still-forming candle

    if start_dt >= end_dt:
        print("Nothing to download — data already up to date.", flush=True)
        sys.exit(0)

    new_data = download(start_dt, end_dt)

    if new_data.empty:
        print("No new data received.", flush=True)
        sys.exit(0)

    # Merge, deduplicate, sort
    if not existing.empty:
        combined = pd.concat([existing, new_data], ignore_index=True)
    else:
        combined = new_data

    before = len(combined)
    combined = combined.drop_duplicates(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    print(f"Deduplication: {before:,} → {len(combined):,} rows", flush=True)

    # Same-window target + window_ts (overwrites stale labels from prior appends)
    combined = add_target(combined)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    combined.to_parquet(args.out, index=False)
    print(f"Saved {len(combined):,} rows to {args.out}", flush=True)

    # Quick sanity check
    print(f"\nTarget distribution:")
    print(combined["target"].value_counts().to_string())
    print(f"Class balance (UP rate): {combined['target'].mean():.4f}")


if __name__ == "__main__":
    main()
