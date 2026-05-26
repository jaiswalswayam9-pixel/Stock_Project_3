# 🔮 StockVision AI

**Enterprise-Grade AI Stock Price Analytics & Next-Day Forecasting Platform**

StockVision AI is a professional machine learning-powered stock prediction dashboard designed to predict the next-day adjusted close price for high-volume equities (`TSLA`, `AAPL`, `MSFT`). The platform integrates a time-series feature engineering pipeline, registers and validates multiple ML model architectures, automatically loads the optimal performer for inference, and exposes analytics via a modern, dark-themed responsive dashboard and RESTful APIs.

---

## 🚀 Key Features

* **Multi-Model Pipeline Architecture**: Compares five standard regression architectures (Linear Regression, Decision Tree Regressor, Random Forest Regressor, Gradient Boosting Regressor, and XGBoost Regressor) on validation subsets.
* **Optimal Engine Autoselection**: Dynamically evaluates models by coefficient of determination ($R^2$ score) and registers the best performer for live inference.
* **Advanced Financial Feature Engineering**: Includes 15+ mathematical variables (Simple Moving Averages, Exponential Moving Averages, Price Volatility, Intraday Range, Volume Ratios, Momentum Oscillators, and Relative Strength Index).
* **Interactive Charting Dashboard**: Modern glassmorphic dark-mode dashboard showcasing price series trends, forecast overlays, error comparisons, and relative feature importance.
* **Historical Database Browser**: Searchable, paginated browser displaying the raw SQLite dataset records with colored market indicators.
* **Programmatic REST APIs**: Clean JSON endpoints supporting data extraction and real-time inference calls.

---

## 🛠️ Technical Stack

* **Backend Web Server**: Flask (Python)
* **Predictive ML Pipelines**: Scikit-Learn, XGBoost, Pandas, NumPy
* **Persistent Storage**: SQLite Database Engine
* **Frontend Design System**: Pure CSS3 variables with responsive grid structures
* **Visualizations**: Chart.js v4 (Canvas rendering)
* **Model Serialization**: Joblib

---

## 📁 Directory Architecture

```
StockVision_AI/
├── app.py                  # Flask Application Router & API Controllers
├── train_model.py          # Time-Series ML Training & Validation Pipeline
├── predict.py              # Dynamic Feature Generator & Inference Engine
├── stock_data.db           # SQLite Stock Database (Pre-loaded)
├── best_model.pkl          # Serialized Optimal Estimator (Generated)
├── feature_columns.pkl     # Registered Predictor Columns (Generated)
├── scaler.pkl              # Fitted MinMaxScaler/StandardScaler (Generated)
├── model_results.csv       # Comparative Pipeline Validation Logs (Generated)
├── training_history.json   # Training Run Metadata (Generated)
├── requirements.txt        # Python Packages Directory
├── README.md               # Operations & Architecture Manual
│
├── static/
│   ├── style.css           # Global Theme & Typography Stylesheet
│   └── dashboard.js        # Chart.js Visual Configuration & Counters
│
└── templates/
    ├── base.html           # Core Navigation Sidebar Layout Skeleton
    ├── index.html          # Dashboard Home & Active Signals Page
    ├── predictions.html    # Detailed Forecast Overlays & Feature Weights
    ├── database.html       # Historical Database Ledger Browser
    └── models.html         # Model Comparative Calibration Analytics
```

---

## 🏎️ Quick Start Operations

### 1. Install Dependencies
Set up your virtual environment and install the required modules:
```bash
pip install -r requirements.txt
```

### 2. Run the Machine Learning Pipeline
Train, validate, and serialize the optimal forecasting model:
```bash
python train_model.py
```
This script will:
* Load historical prices from SQLite.
* Compute technical indicators.
* Split data chronologically (80/20 train/test).
* Calibrate and compare the regression candidates.
* Save the best model, feature list, fitted scaler, and model metrics.

### 3. Start the Web Dashboard
Launch the Flask server:
```bash
python app.py
```
* Access the interactive UI at: **[http://127.0.0.1:5000](http://127.0.0.1:5000)**

---

## 🧬 Feature Engineering Specifications

The training pipeline constructs the following indicators per symbol group:
* **SMA (5, 10, 20 Days)**: Simple Moving Averages capturing short-to-medium momentum.
* **EMA (5, 12 Days)**: Exponential Moving Averages prioritizing recent prices.
* **Lags (1, 2, 3 Days)**: Lagged values representing autocorrelation shifts.
* **Volatility (5, 10 Days)**: Rolling Standard Deviation indicating recent price dispersion.
* **Intraday Metrics**: Absolute daily high-low range and daily range as a percentage of close.
* **Price Momentum**: 5-day rate of change percentage.
* **Volume Indicators**: 5-day volume average and ratio of current volume to average.
* **RSI (14 Days)**: Relative Strength Index calculation mapping asset velocity.

---

## 📊 RESTful APIs Directory

| HTTP Method | Route | Output Format | Description |
|:---|:---|:---|:---|
| **GET** | `/api/stocks` | JSON | Fetch stock price entries with pagination & filter query params: `?page=1&per_page=50&symbol=TSLA` |
| **GET** | `/api/predict/<symbol>` | JSON | Generate next-day close prediction & confidence rating for `TSLA`, `AAPL`, or `MSFT` |
| **GET** | `/api/model-results` | JSON | Retrieve comparative model training history and validation metrics |
| **GET** | `/api/chart-data/<symbol>` | JSON | Fetch the last 30 historical close entries for chart line rendering |

---

## 📜 License
StockVision AI is distributed under the MIT License.
