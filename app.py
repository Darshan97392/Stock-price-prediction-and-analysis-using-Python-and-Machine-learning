
import os
import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
import streamlit as st

from keras.models import load_model
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score
)


# --------------------------------------------------
# Streamlit Page Configuration
# --------------------------------------------------
st.set_page_config(
    page_title="Stock Market Predictor",
    layout="wide"
)

st.header("📈 Stock Price Predictor")


# --------------------------------------------------
# Stock Ticker Input
# --------------------------------------------------
stock = st.text_input(
    "Enter stock ticker",
    value="GOOG"
).strip().upper()

start = "2012-01-01"
end = "2022-12-21"

if not stock:
    st.warning("Please enter a stock ticker.")
    st.stop()


# --------------------------------------------------
# Download Stock Data
# --------------------------------------------------
@st.cache_data(show_spinner=False)
def download_stock_data(ticker, start_date, end_date):
    df = yf.download(
        ticker,
        start=start_date,
        end=end_date,
        auto_adjust=False,
        progress=False,
        multi_level_index=False
    )

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    return df


with st.spinner(f"Downloading data for {stock}..."):
    try:
        data = download_stock_data(stock, start, end)
    except Exception as e:
        st.error(f"Error downloading stock data: {e}")
        st.stop()


if data.empty:
    st.error(
        f"No historical data found for {stock}. "
        "Check the ticker symbol and try again."
    )
    st.stop()


required_columns = ["Open", "High", "Low", "Close"]

if not all(col in data.columns for col in required_columns):
    st.error("Open, High, Low, or Close price data is unavailable.")
    st.stop()


data = data[required_columns].dropna()

if len(data) < 250:
    st.error(
        "Insufficient historical data. "
        "At least 250 trading days are required."
    )
    st.stop()


# --------------------------------------------------
# Display Historical Stock Data
# --------------------------------------------------
st.subheader(f"Historical Stock Data: {stock}")

st.dataframe(
    data.round(2),
    use_container_width=True
)


# --------------------------------------------------
# Display Latest OHLC Prices
# --------------------------------------------------
latest = data.iloc[-1]

col1, col2, col3, col4 = st.columns(4)

col1.metric("Latest Open Price", f"{latest['Open']:.2f}")
col2.metric("Latest High Price", f"{latest['High']:.2f}")
col3.metric("Latest Low Price", f"{latest['Low']:.2f}")
col4.metric("Latest Close Price", f"{latest['Close']:.2f}")


# --------------------------------------------------
# Calculate Moving Averages
# --------------------------------------------------
ma_50days = data["Close"].rolling(window=50).mean()
ma_100days = data["Close"].rolling(window=100).mean()
ma_200days = data["Close"].rolling(window=200).mean()


# --------------------------------------------------
# Closing Price vs. 50-Day Moving Average Graph
# --------------------------------------------------
st.subheader("Closing Price vs. 50-Day Moving Average")

fig1, ax1 = plt.subplots(figsize=(12, 5))

ax1.plot(
    data.index,
    data["Close"],
    color="green",
    label="Closing Price"
)

ax1.plot(
    data.index,
    ma_50days,
    color="red",
    label="50-Day Moving Average"
)

ax1.set_xlabel("Date")
ax1.set_ylabel("Price")
ax1.set_title(f"{stock} - 50-Day Moving Average")
ax1.legend()
ax1.grid(alpha=0.3)

fig1.tight_layout()
st.pyplot(fig1)
plt.close(fig1)


# --------------------------------------------------
# 50-Day Moving Average Table
# --------------------------------------------------
st.subheader("📊 50-Day Moving Average Values")

ma_50_table = pd.DataFrame({
    "Date": data.index.strftime("%Y-%m-%d"),
    "Closing Price": data["Close"].values,
    "50-Day Moving Average": ma_50days.values
})

ma_50_table = ma_50_table.round(2)

st.dataframe(
    ma_50_table,
    use_container_width=True,
    hide_index=True
)

st.download_button(
    label="Download 50-Day Moving Average CSV",
    data=ma_50_table.to_csv(index=False).encode("utf-8"),
    file_name=f"{stock}_50_day_moving_average.csv",
    mime="text/csv",
    key="download_ma50"
)


# --------------------------------------------------
# Closing Price vs. 100-Day and 200-Day Moving Averages
# --------------------------------------------------
st.subheader(
    "Closing Price vs. 100-Day and 200-Day Moving Averages"
)

fig2, ax2 = plt.subplots(figsize=(12, 5))

ax2.plot(
    data.index,
    data["Close"],
    color="green",
    label="Closing Price"
)

ax2.plot(
    data.index,
    ma_100days,
    color="red",
    label="100-Day Moving Average"
)

ax2.plot(
    data.index,
    ma_200days,
    color="blue",
    label="200-Day Moving Average"
)

ax2.set_xlabel("Date")
ax2.set_ylabel("Price")
ax2.set_title(f"{stock} - Moving Average Analysis")
ax2.legend()
ax2.grid(alpha=0.3)

fig2.tight_layout()
st.pyplot(fig2)
plt.close(fig2)


# --------------------------------------------------
# 100-Day and 200-Day Moving Average Table
# --------------------------------------------------
st.subheader("📊 100-Day and 200-Day Moving Average Values")

ma_comparison_table = pd.DataFrame({
    "Date": data.index.strftime("%Y-%m-%d"),
    "Closing Price": data["Close"].values,
    "100-Day Moving Average": ma_100days.values,
    "200-Day Moving Average": ma_200days.values
})

ma_comparison_table = ma_comparison_table.round(2)

st.dataframe(
    ma_comparison_table,
    use_container_width=True,
    hide_index=True
)

st.download_button(
    label="Download 100-Day and 200-Day Moving Average CSV",
    data=ma_comparison_table.to_csv(index=False).encode("utf-8"),
    file_name=f"{stock}_100_200_day_moving_averages.csv",
    mime="text/csv",
    key="download_ma100_200"
)


# --------------------------------------------------
# Load the Trained Model
# --------------------------------------------------
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mymodel.h5")

try:
    if not os.path.isfile(MODEL_PATH):
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}. "
            "Make sure Google Drive is mounted or update MODEL_PATH."
        )

    model = load_model(MODEL_PATH, compile=False)

except Exception as e:
    st.error(f"Could not load model: {e}")
    st.stop()


# --------------------------------------------------
# Prepare Training and Testing Data
# --------------------------------------------------
st.subheader("Stock Price Prediction")

close_data = data[["Close"]].copy()

split_index = int(len(close_data) * 0.80)

train_data = close_data.iloc[:split_index]
test_data = close_data.iloc[split_index:]

if len(train_data) <= 100 or len(test_data) == 0:
    st.error("Not enough training or testing data.")
    st.stop()


# --------------------------------------------------
# Scale the Closing Prices
# --------------------------------------------------
scaler = MinMaxScaler(feature_range=(0, 1))
scaler.fit(train_data)

# Include previous 100 trading days as context
test_input = pd.concat([
    train_data.tail(100),
    test_data
])

test_scaled = scaler.transform(test_input)


# --------------------------------------------------
# Create Sequences of 100 Trading Days
# --------------------------------------------------
X_test = []

for i in range(100, len(test_scaled)):
    X_test.append(test_scaled[i - 100:i])

X_test = np.array(X_test)

if X_test.size == 0:
    st.error("Unable to create test sequences.")
    st.stop()


# --------------------------------------------------
# Check Model Input Shape
# --------------------------------------------------
if len(model.input_shape) != 3:
    st.error(
        "The model must accept 3D sequence input "
        "(samples, time steps, features)."
    )
    st.stop()

expected_steps = model.input_shape[1]
expected_features = model.input_shape[2]

if expected_steps not in (None, 100):
    st.error(
        f"The model expects {expected_steps} time steps, "
        "but this code uses 100."
    )
    st.stop()

if expected_features not in (None, 1):
    st.error(
        f"The model expects {expected_features} features, "
        "but this code supplies only closing prices."
    )
    st.stop()


# --------------------------------------------------
# Generate Predictions
# --------------------------------------------------
try:
    with st.spinner("Generating stock price predictions..."):
        predicted_scaled = model.predict(X_test, verbose=0)

    predicted_scaled = np.asarray(predicted_scaled)

    if predicted_scaled.size != len(X_test):
        st.error(
            "The model must return exactly one closing-price "
            "prediction for each input sequence."
        )
        st.stop()

    predicted_scaled = predicted_scaled.reshape(-1, 1)

    predicted_prices = scaler.inverse_transform(
        predicted_scaled
    ).flatten()

except Exception as e:
    st.error(f"Prediction failed: {e}")
    st.stop()


# --------------------------------------------------
# Prepare Original Prices and Dates
# --------------------------------------------------
original_prices = test_data["Close"].to_numpy().flatten()
prediction_dates = test_data.index

if not (
    len(original_prices)
    == len(predicted_prices)
    == len(prediction_dates)
):
    st.error(
        "The original prices, predicted prices, "
        "and prediction dates do not have matching lengths."
    )
    st.stop()


# --------------------------------------------------
# Original vs. Predicted Price Table
# --------------------------------------------------
comparison = pd.DataFrame({
    "Time": pd.to_datetime(prediction_dates).strftime("%Y-%m-%d"),
    "Original Price": original_prices,
    "Predicted Price": predicted_prices
})

comparison["Difference"] = (
    comparison["Predicted Price"] - comparison["Original Price"]
)

comparison = comparison.round({
    "Original Price": 2,
    "Predicted Price": 2,
    "Difference": 2
})

st.subheader("Original vs. Predicted Price Table")

st.dataframe(
    comparison[
        [
            "Time",
            "Original Price",
            "Predicted Price",
            "Difference"
        ]
    ],
    use_container_width=True,
    hide_index=True
)


# --------------------------------------------------
# Download Prediction Table as CSV
# --------------------------------------------------
csv_data = comparison[
    [
        "Time",
        "Original Price",
        "Predicted Price",
        "Difference"
    ]
].to_csv(index=False).encode("utf-8")

st.download_button(
    label="Download Prediction Table as CSV",
    data=csv_data,
    file_name=f"{stock}_prediction_comparison.csv",
    mime="text/csv",
    key="download_predictions"
)


# --------------------------------------------------
# Original vs. Predicted Price Graph
# --------------------------------------------------
st.subheader("Original Price vs. Predicted Price Graph")

try:
    graph_data = pd.DataFrame({
        "Date": pd.to_datetime(prediction_dates),
        "Original Price": original_prices,
        "Predicted Price": predicted_prices
    }).dropna()

    if graph_data.empty:
        st.warning(
            "No valid data is available to display the graph."
        )
    else:
        fig3, ax3 = plt.subplots(figsize=(14, 6))

        ax3.plot(
            graph_data["Date"],
            graph_data["Original Price"],
            color="green",
            linewidth=2,
            label="Original Price"
        )

        ax3.plot(
            graph_data["Date"],
            graph_data["Predicted Price"],
            color="red",
            linewidth=2,
            label="Predicted Price"
        )

        ax3.set_title(
            f"{stock} - Original Price vs. Predicted Prices"
        )
        ax3.set_xlabel("Date")
        ax3.set_ylabel("Closing Price")
        ax3.legend()
        ax3.grid(True, alpha=0.3)

        fig3.autofmt_xdate()
        fig3.tight_layout()

        st.pyplot(fig3, clear_figure=True)
        plt.close(fig3)

except Exception as e:
    st.error(f"Unable to display the prediction graph: {e}")


# --------------------------------------------------
# Display Final Status
# --------------------------------------------------
st.success(
    f"Stock prediction and model evaluation completed for {stock}!"
)

st.caption(
    "Note: Historical test-set predictions are not guaranteed "
    "to predict future stock prices. Model performance depends "
    "on the training data and market conditions."
)
# --------------------------------------------------
# Model Performance Evaluation
# --------------------------------------------------
st.subheader("📊 Model Performance Evaluation")

mse = mean_squared_error(original_prices, predicted_prices)
mae = mean_absolute_error(original_prices, predicted_prices)
rmse = np.sqrt(mse)
r2 = r2_score(original_prices, predicted_prices)

col1, col2, col3, col4 = st.columns(4)

col1.metric("MSE", f"{mse:.4f}")
col2.metric("MAE", f"{mae:.4f}")
col3.metric("RMSE", f"{rmse:.4f}")
col4.metric("R² Score", f"{r2:.4f}")


# --------------------------------------------------
# Display Metric Explanation
# --------------------------------------------------
with st.expander("Understand Evaluation Metrics"):
    st.write("""
    **1. Mean Squared Error (MSE):**
    Measures the average squared difference between actual
    and predicted stock prices.

    **2. Mean Absolute Error (MAE):**
    Measures the average absolute prediction error.

    **3. Root Mean Squared Error (RMSE):**
    Measures prediction error in the same unit as the stock price.

    **4. R² Score:**
    Measures how well the model explains the variation in actual
    stock prices. A value closer to 1 generally indicates a better fit.
    A negative value means the predictions perform worse than
    predicting the mean of the actual prices on this test set.
    """)