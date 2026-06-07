import pandas as pd
import pandas_ta as ta
import joblib
import xgboost as xgb
from sklearn.metrics import classification_report, accuracy_score

def train_xgboost_predictor():
    print("Loading data...")
    df = pd.read_parquet("btc_5m_data.parquet")

    # Feature Engineering
    df['RSI'] = ta.rsi(df['close'], length=14)
    df['EMA9'] = ta.ema(df['close'], length=9)
    df['EMA21'] = ta.ema(df['close'], length=21)
    df['ROC'] = ta.roc(df['close'], length=10)
    df['ATR'] = ta.atr(df['high'], df['low'], df['close'], length=14)
    df['HOUR'] = pd.to_datetime(df['timestamp'], unit='ms').dt.hour
    df['VOL_RATIO'] = df['volume'] / df['volume'].rolling(20).mean()
    
    # CRITICAL: Future-shift the target to avoid data leakage
    # We want to predict if the NEXT candle's close > open
    df['target'] = (df['close'].shift(-1) > df['open'].shift(-1)).astype(int)
    df.dropna(inplace=True)

    features = ['RSI', 'EMA9', 'EMA21', 'ROC', 'ATR', 'HOUR', 'VOL_RATIO']
    X = df[features]
    y = df['target']

    # Chronological Split
    split_idx = int(len(df) * 0.8)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

    print(f"Training XGBoost on {len(X_train)} candles...")

    # XGBoost Classifier
    model = xgb.XGBClassifier(
        n_estimators=500,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        n_jobs=-1,
        random_state=42
    )

    model.fit(X_train, y_train)

    # Evaluation
    y_pred = model.predict(X_test)
    print("\n--- XGBoost Performance ---")
    print(f"Accuracy: {accuracy_score(y_test, y_pred):.2%}")
    print(classification_report(y_test, y_pred))

    # Save
    joblib.dump(model, 'btc_xgboost_v1.pkl')
    print("Model saved as 'btc_xgboost_v1.pkl'")

if __name__ == "__main__":
    train_xgboost_predictor()