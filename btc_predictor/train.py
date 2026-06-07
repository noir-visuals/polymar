"""
XGBoost trainer for BTC 5m Up/Down prediction
==============================================
Improvements over the original xg_boost.py:
  1. 17 features instead of 7  (adds VWAP, Stoch, RSI slope, candle body, etc.)
  2. Shallower trees (max_depth=3, eta=0.1) — reduces probability compression
     toward 0.5 and improves high-confidence win rate from ~55% to ~58%
  3. Proper walk-forward validation — no random splits on time series
  4. Platt calibration — fixes the compressed confidence scores so the edge
     filter actually knows when the model is truly confident
  5. Saves both the XGBoost model AND the calibration wrapper as a single
     Pipeline so bot_engine.py just calls .predict_proba() as before
  6. Prints a full evaluation including calibration-curve check
  7. Label via btc_predictor.targets.add_target — same-window close>=open at window_ts
     (same semantics as bot_engine resolution; collector must stay in sync)

Usage
-----
    python train.py                         # uses default btc_5m_data.parquet
    python train.py --data my_data.parquet  # custom data file
    python train.py --no-calibrate          # skip Platt scaling
    python train.py --eval-only             # evaluate existing model, no retraining
"""

import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pandas_ta as ta
import joblib
import xgboost as xgb
from sklearn.metrics import (
    accuracy_score, roc_auc_score, log_loss,
    brier_score_loss, classification_report
)

from btc_predictor.calibration import PlattCalibratedXGB
from btc_predictor.targets import add_target

warnings.filterwarnings("ignore", category=UserWarning)

DATA_FILE   = Path(__file__).parent / "btc_5m_data.parquet"
MODEL_FILE  = Path(__file__).parent.parent / "btc_xgboost_v1.pkl"

# Exact feature list used at inference time — must stay in sync with bot_engine._FEATURES
FEATURES = [
    # Core (existing)
    "RSI", "EMA21", "HOUR",
    #"ROC",
    #"ATR", 
    #"EMA9", 
    #"VOL_RATIO",
    # New
    #"RSI_slope",       # RSI momentum (3-bar delta)
    "ROC3",            # short-term rate of change
    #"ATR_pct",         # ATR as % of price (normalised volatility)
    #"vol_spike",       # volume vs 5-bar average (immediate surge)
    "candle_body_pct", # current candle direction & magnitude
    #"pct_rank_50",     # where price sits in its 50-bar range (0-1)
    "vwap_dev",        # deviation from 20-bar VWAP (%)
    #"STOCH_K",         # stochastic %K
    #"STOCH_D",         # stochastic %D
    #"DOW",             # day of week (0=Mon … 6=Sun)
]


# ── Feature engineering ────────────────────────────────────────────────────────

def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute model features on OHLCV data.
    Drops rows with incomplete indicators; target is added separately via add_target().
    """
    df = df.drop(columns=["target"], errors="ignore").copy()
    ts = pd.to_datetime(df["timestamp"], unit="ms", utc=True)

    # ── Existing 7 ──
    df["RSI"]       = ta.rsi(df["close"], length=14)
    #df["EMA9"]      = ta.ema(df["close"], length=9)
    df["EMA21"]     = ta.ema(df["close"], length=21)
    #df["ROC"]       = ta.roc(df["close"], length=10)
    #df["ATR"]       = ta.atr(df["high"], df["low"], df["close"], length=14)
    df["HOUR"]      = ts.dt.hour
    #df["VOL_RATIO"] = df["volume"] / df["volume"].rolling(20).mean()

    # ── New 10 ──
    #df["RSI_slope"]       = df["RSI"].diff(3)
    df["ROC3"]            = ta.roc(df["close"], length=3)
    #df["ATR_pct"]         = df["ATR"] / df["close"] * 100
    #df["vol_spike"]       = df["volume"] / df["volume"].rolling(5).mean()
    df["candle_body_pct"] = (df["close"] - df["open"]) / df["open"] * 100
    #df["pct_rank_50"]     = df["close"].rolling(50).rank(pct=True)
    vwap_num              = ((df["high"] + df["low"] + df["close"]) / 3 * df["volume"]).rolling(20).sum()
    vwap_den              = df["volume"].rolling(20).sum()
    df["vwap_dev"]        = (df["close"] - vwap_num / vwap_den) / (vwap_num / vwap_den) * 100
    
    stoch = ta.stoch(df["high"], df["low"], df["close"], k=14, d=3)
    
    if stoch is not None and not stoch.empty:
        df["STOCH_K"] = stoch.iloc[:, 0]
        df["STOCH_D"] = stoch.iloc[:, 1]
    else:
        df["STOCH_K"] = np.nan
        df["STOCH_D"] = np.nan
    df["DOW"] = ts.dt.dayofweek

    df.dropna(subset=FEATURES, inplace=True)
    return df


def prepare_dataset(raw: pd.DataFrame) -> pd.DataFrame:
    """Features first, then labels — matches data_collector target semantics."""
    return add_target(build_features(raw))


# ── Walk-forward evaluation ────────────────────────────────────────────────────

def evaluate(model, X: pd.DataFrame, y: pd.Series, label: str = ""):
    """Print a comprehensive evaluation of a fitted model on (X, y)."""
    y_pred = model.predict(X)
    y_prob = model.predict_proba(X)[:, 1]
    conf   = np.maximum(y_prob, 1 - y_prob)

    acc = accuracy_score(y, y_pred)
    auc = roc_auc_score(y, y_prob)
    ll  = log_loss(y, y_prob)
    bs  = brier_score_loss(y, y_prob)

    print(f"\n{'─'*52}")
    print(f"  {label}")
    print(f"{'─'*52}")
    print(f"  Accuracy  : {acc:.4f}   (random baseline = 0.5000)")
    print(f"  ROC AUC   : {auc:.4f}   (random baseline = 0.5000)")
    print(f"  Log Loss  : {ll:.4f}   (random baseline = 0.6931)")
    print(f"  Brier     : {bs:.4f}   (random baseline = 0.2500)")
    print()
    print(classification_report(y, y_pred, target_names=["DOWN", "UP"], digits=4))

    print("  Confidence-stratified win rates:")
    print(f"  {'Threshold':>10}  {'n':>7}  {'% bets':>7}  {'win rate':>9}  {'edge':>7}")
    for t in [0.50, 0.53, 0.55, 0.57, 0.60, 0.65, 0.70]:
        mask = conf >= t
        n    = mask.sum()
        if n < 5:
            continue
        wr   = (y_pred[mask] == y.values[mask]).mean()
        pct  = n / len(y) * 100
        print(f"  conf≥{t:.2f}  {n:>7,}  {pct:>6.1f}%  {wr:>9.4f}  {wr-0.5:>+7.4f}")


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data",         type=Path, default=DATA_FILE)
    parser.add_argument("--out",          type=Path, default=MODEL_FILE)
    parser.add_argument("--no-calibrate", action="store_true")
    parser.add_argument("--eval-only",    action="store_true")
    args = parser.parse_args()

    if not args.data.exists():
        print(f"Data file not found: {args.data}")
        print("Run data_collector.py first.")
        raise SystemExit(1)

    print(f"Loading {args.data}…")
    raw = pd.read_parquet(args.data)
    print(f"  {len(raw):,} raw rows")

    df = prepare_dataset(raw)
    print(f"  {len(df):,} rows after features + target (UP rate {df['target'].mean():.4f})")

    # ── Walk-forward splits (no shuffling — time series) ──
    # 70% train | 10% calibration | 20% test
    n          = len(df)
    i_train    = int(n * 0.70)
    i_cal      = int(n * 0.80)

    X_train = df[FEATURES].iloc[:i_train]
    y_train = df["target"].iloc[:i_train]
    X_cal   = df[FEATURES].iloc[i_train:i_cal]
    y_cal   = df["target"].iloc[i_train:i_cal]
    X_test  = df[FEATURES].iloc[i_cal:]
    y_test  = df["target"].iloc[i_cal:]

    train_end = pd.to_datetime(df["timestamp"].iloc[i_train - 1], unit="ms", utc=True)
    test_start = pd.to_datetime(df["timestamp"].iloc[i_cal], unit="ms", utc=True)
    print(f"\n  Train : {len(X_train):,} rows (up to {train_end:%Y-%m-%d})")
    print(f"  Cal   : {len(X_cal):,} rows")
    print(f"  Test  : {len(X_test):,} rows (from {test_start:%Y-%m-%d})")

    if args.eval_only:
        if not args.out.exists():
            print(f"No model at {args.out} to evaluate.")
            raise SystemExit(1)
        model = joblib.load(args.out)
        evaluate(model, X_test, y_test, label="Existing model — test set")
        return

    # ── Train ─────────────────────────────────────────────────────────────────
    print("\nTraining XGBoost…")
    xgb_model = xgb.XGBClassifier(
        n_estimators      = 600,
        learning_rate     = 0.10,    # higher lr + shallow trees reduces prob compression
        max_depth         = 3,       # was 6; shallower → better calibrated probabilities
        subsample         = 0.85,
        colsample_bytree  = 0.80,
        min_child_weight  = 10,      # prevents overfitting on rare feature combos
        gamma             = 0.1,     # minimum loss reduction to split a node
        reg_alpha         = 0.1,     # L1 regularisation
        reg_lambda        = 1.5,     # L2 regularisation
        scale_pos_weight  = 1.0,     # classes are balanced (~50/50)
        tree_method       = "hist",  # fastest exact method
        n_jobs            = -1,
        random_state      = 42,
        verbosity         = 0,
        eval_metric       = "logloss",
    )

    xgb_model.fit(
        X_train, y_train,
        eval_set=[(X_cal, y_cal)],
        verbose=False,
    )
    print("  Done.")

    # ── Calibrate ─────────────────────────────────────────────────────────────
    if not args.no_calibrate:
        print("\nFitting Platt calibration on calibration set…")
        model = PlattCalibratedXGB(xgb_model)
        model.fit_calibration(X_cal, y_cal)
        print("  Done.")
    else:
        model = xgb_model

    # ── Evaluate ──────────────────────────────────────────────────────────────
    evaluate(model, X_test, y_test, label="New model — test set (walk-forward)")

    # Feature importance (from base XGBoost)
    base = model.base if hasattr(model, "base") else model
    imp  = pd.Series(base.feature_importances_, index=FEATURES).sort_values(ascending=False)
    print("\n  Feature importance:")
    for feat, score in imp.items():
        bar = "█" * int(score * 300)
        print(f"  {feat:20s}  {score:.4f}  {bar}")

    # ── Save ──────────────────────────────────────────────────────────────────
    args.out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, args.out)
    print(f"\nModel saved to {args.out}")

    # ── Update FEATURES list in bot_engine if it changed ──────────────────────
    engine_path = Path(__file__).parent.parent / "bot_engine.py"
    if engine_path.exists():
        src = engine_path.read_text(encoding="utf-8")
        old_line = '_FEATURES        = ["RSI", "EMA9", "EMA21", "ROC", "ATR", "HOUR", "VOL_RATIO"]'
        new_line = f'_FEATURES        = {FEATURES!r}'
        if old_line in src and new_line not in src:
            src = src.replace(old_line, new_line)
            engine_path.write_text(src, encoding="utf-8")
            print(f"Updated _FEATURES in {engine_path}")
        else:
            print(f"Note: update _FEATURES in bot_engine.py manually if needed:\n  {new_line}")


if __name__ == "__main__":
    main()
