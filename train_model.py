"""
Train an LSTM model for stock closing-price prediction.

The model uses the first 80% of the selected stock's historical closing prices
and 100 previous trading days to predict the next closing price.
"""

import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.preprocessing import MinMaxScaler
from keras.layers import Dense, Dropout, LSTM
from keras.models import Sequential

START_DATE = "2012-01-01"
END_DATE = "2022-12-21"  # yfinance treats the end date as exclusive
DEFAULT_TICKER = "GOOG"
LOOKBACK = 100
MODEL_OUTPUT = "mymodel.h5"


def download_data(ticker: str) -> pd.DataFrame:
    data = yf.download(
        ticker,
        start=START_DATE,
        end=END_DATE,
        auto_adjust=False,
        progress=False,
        multi_level_index=False,
    )
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)

    if data.empty or "Close" not in data.columns:
        raise ValueError(f"No closing-price data was returned for {ticker}.")
    return data[["Close"]].dropna()


def create_sequences(values: np.ndarray, lookback: int):
    features, targets = [], []
    for index in range(lookback, len(values)):
        features.append(values[index - lookback:index])
        targets.append(values[index, 0])
    return np.asarray(features), np.asarray(targets)


def build_model():
    model = Sequential([
        LSTM(units=50, activation="relu", return_sequences=True,
             input_shape=(LOOKBACK, 1)),
        Dropout(0.2),
        LSTM(units=60, activation="relu", return_sequences=True),
        Dropout(0.3),
        LSTM(units=80, activation="relu", return_sequences=True),
        Dropout(0.4),
        LSTM(units=120, activation="relu"),
        Dropout(0.5),
        Dense(units=1),
    ])
    model.compile(optimizer="adam", loss="mean_squared_error")
    return model


def main():
    ticker = input(f"Enter stock ticker [{DEFAULT_TICKER}]: ").strip().upper()
    ticker = ticker or DEFAULT_TICKER

    print(f"Downloading historical data for {ticker}...")
    close_data = download_data(ticker)

    split_index = int(len(close_data) * 0.80)
    train_data = close_data.iloc[:split_index]

    if len(train_data) <= LOOKBACK:
        raise ValueError("Not enough training data to create 100-day sequences.")

    scaler = MinMaxScaler(feature_range=(0, 1))
    train_scaled = scaler.fit_transform(train_data)
    X_train, y_train = create_sequences(train_scaled, LOOKBACK)

    print(f"Training samples: {len(X_train)}")
    model = build_model()
    model.fit(X_train, y_train, epochs=50, batch_size=32, verbose=1)

    model.save(MODEL_OUTPUT)
    print(f"Model saved as: {MODEL_OUTPUT}")
    print("Copy/keep this file in the same folder as app.py before launching Streamlit.")


if __name__ == "__main__":
    main()
