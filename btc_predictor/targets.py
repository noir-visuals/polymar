"""Shared label logic for collector and trainer."""

import pandas as pd

FIVE_MIN_SEC = 300


def _align_5m(df: pd.DataFrame) -> pd.DataFrame:
    """Keep candles whose open is on a 5m UTC boundary; add window_ts (Unix seconds)."""
    df = df.copy()
    open_sec = df["timestamp"] // 1000
    on_boundary = open_sec % FIVE_MIN_SEC == 0
    if not on_boundary.all():
        df = df.loc[on_boundary]
    df["window_ts"] = open_sec.astype("int64")
    return df.reset_index(drop=True)


def add_target(df: pd.DataFrame) -> pd.DataFrame:
    """
    Same-window target (Polymarket BTC 5m resolution): 1 if close >= open on the
    5m bar at window_ts (candle open time, UTC, floored to 300s).
    """
    df = _align_5m(df)
    df["target"] = (df["close"] >= df["open"]).astype("int8")
    return df
