# Stock Market Prediction using LSTM

A Python-based stock market analysis and prediction project. It uses an LSTM
(Long Short-Term Memory) neural network to learn patterns in historical stock
closing prices and a Streamlit dashboard to display stock data, moving averages,
predictions and evaluation metrics.

## Project features

- Download historical stock market data using Yahoo Finance (`yfinance`).
- Select a stock ticker in the Streamlit application (default: `GOOG`).
- Display historical Open, High, Low and Close (OHLC) prices.
- Calculate and visualize 50-day, 100-day and 200-day moving averages.
- Train an LSTM model using the previous 100 trading days as input.
- Compare actual and predicted closing prices on the test period.
- Display MSE, MAE, RMSE and R² evaluation metrics.
- Download moving-average and prediction comparison tables as CSV files.

## Technologies used

- Python
- TensorFlow / Keras
- LSTM (Deep Learning)
- Streamlit
- NumPy and Pandas
- Scikit-learn
- Matplotlib
- yfinance

## Repository structure

```text
stock-prediction-lstm/
│
├── app.py              # Streamlit dashboard
├── train_model.py      # Script to train and save the LSTM model
├── requirements.txt    # Python dependencies
├── .gitignore          # Files excluded from Git
└── README.md           # Project documentation
```

> **Model file:** `mymodel.h5` is generated when you run `train_model.py`.
> It is not included in this repository. Train the model locally before
> launching the dashboard. The `.gitignore` file excludes model files because
> trained weights can be large.

## Requirements

- Python 3.10 or 3.11 (recommended)
- Internet connection to download historical stock data
- A machine with sufficient memory to train an LSTM model

## Installation and setup

### 1. Clone the repository

Replace `YOUR-USERNAME` with your GitHub username.

```bash
git clone https://github.com/YOUR-USERNAME/stock-prediction-lstm.git
cd stock-prediction-lstm
```

### 2. Create and activate a virtual environment

**Windows (PowerShell):**

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

**Windows (Command Prompt):**

```cmd
python -m venv venv
venv\Scripts\activate
```

**macOS / Linux:**

```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Train the LSTM model

Run:

```bash
python train_model.py
```

When prompted, enter a stock ticker (for example, `GOOG`) or press Enter
to use the default ticker. Training may take some time. After training
finishes, the script creates:

```text
mymodel.h5
```

Keep `mymodel.h5` in the same project folder as `app.py`.

### 5. Run the Streamlit application

```bash
streamlit run app.py
```

Streamlit will display a local URL in the terminal. Open that URL in your
browser to use the dashboard.

## How the model works

1. Historical closing-price data is downloaded for the selected ticker.
2. The data is divided chronologically: 80% for training and 20% for testing.
3. `MinMaxScaler` scales the training closing prices to the range 0 to 1.
4. The training data is converted into sequences of 100 trading days.
5. An LSTM network is trained to predict the next scaled closing price.
6. The Streamlit application loads the saved model, prepares test sequences,
   generates predictions and converts predictions back to the stock-price scale.
7. Predicted prices are compared with actual test-period prices.

## Evaluation metrics

| Metric | Meaning |
|---|---|
| MSE | Mean Squared Error; average squared prediction error. |
| MAE | Mean Absolute Error; average absolute prediction error. |
| RMSE | Root Mean Squared Error; prediction error in the price unit. |
| R² | Indicates how well predictions explain variation in actual prices. |

## Important notes and limitations

- The default training period is 2012-01-01 to 2022-12-21. The end date is
  exclusive in Yahoo Finance downloads.
- The dashboard evaluates predictions on the historical test period. It does
  **not** provide a guaranteed forecast of future stock prices.
- Stock prices are affected by many factors that are not included in this
  model. Prediction results should not be treated as financial advice.
- Yahoo Finance data availability and ticker formats may vary.
- The model is trained for the ticker entered in `train_model.py`. For a
  meaningful evaluation, train a separate model for the ticker you intend
  to analyze in the dashboard.
- The dashboard's ticker input downloads data for the ticker selected there;
  the saved model must have been trained for the same ticker and compatible
  training period.

