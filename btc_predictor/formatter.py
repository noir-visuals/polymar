import pandas as pd
import pandas_ta as ta
import joblib
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix

def train_btc_predictor():
    # 1. Load Data
    print("Loading data...")
    df = pd.read_parquet("btc_5m_data.parquet")

    # 2. Feature Engineering
    print("Engineering features...")
# ... inside train_btc_predictor ...
    
    # 2. Feature Engineering (Ensure indicators are added to the list)
    df['RSI'] = ta.rsi(df['close'], length=14)
    df['EMA9'] = ta.ema(df['close'], length=9)
    df['EMA21'] = ta.ema(df['close'], length=21)
    df['ROC'] = ta.roc(df['close'], length=10)
    df['ATR'] = ta.atr(df['high'], df['low'], df['close'], length=14)
    df['HOUR'] = pd.to_datetime(df['timestamp'], unit='ms').dt.hour
    df['VOL_RATIO'] = df['volume'] / df['volume'].rolling(20).mean()
    df.dropna(inplace=True)

    # 3. UPDATE THIS LIST
    features = ['RSI', 'EMA9', 'EMA21', 'ROC', 'ATR', 'HOUR', 'VOL_RATIO']
    X = df[features]
    
    # DATA LEAKAGE CHECK:
    # Ensure 'target' represents the FUTURE, not the CURRENT candle
    # If your target is currently (close > open), change it to:
    # y = (df['close'].shift(-1) > df['open'].shift(-1)).astype(int)
    # Then drop the last row which will now have a NaN target
    y = df['target']
    # 4. Chronological Split (Time-Series)
    split_idx = int(len(df) * 0.8)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

    print(f"Training on {len(X_train)} candles, Testing on {len(X_test)} candles.")

    # 5. Model Training
    print("Training Random Forest...")
    model = RandomForestClassifier(n_estimators=200, max_depth=10, n_jobs=-1, random_state=42)
    model.fit(X_train, y_train)

    # 6. Evaluation
    y_pred = model.predict(X_test)
    print("\n--- Model Performance ---")
    print(f"Accuracy: {accuracy_score(y_test, y_pred):.2%}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    # 7. Feature Importance Analysis
    importances = pd.Series(model.feature_importances_, index=features)
    print("\nFeature Importance:")
    print(importances.sort_values(ascending=False))
    
    # Optional: Save visualization of importance
    importances.plot(kind='barh', title="Feature Importance")
    plt.tight_layout()
    plt.show()

    # 8. Save the model for the bot
    joblib.dump(model, 'btc_classifier_v1.pkl')
    print("\nModel saved as 'btc_classifier_v1.pkl'. Ready for integration!")

if __name__ == "__main__":
    train_btc_predictor()