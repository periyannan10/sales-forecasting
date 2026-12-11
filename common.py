"""Shared helpers for the Sales Forecasting project."""
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "dataset" / "sales_data.csv"
OUTPUT = ROOT / "output"
GRAPHS = ROOT / "graphs"
MODELS = ROOT / "models"
DATE_COL = "Sale_Date"
SALES_COL = "Sales_Amount"
FEATURES = ["day", "month", "dayofweek", "dayofyear", "year", "lag_1", "lag_7", "lag_14", "lag_28", "rolling_mean_7", "rolling_mean_28"]

def load_daily():
    path = OUTPUT / "daily_sales.csv"
    if not path.exists():
        raise FileNotFoundError("Run 03_eda.py first to create daily_sales.csv")
    data = pd.read_csv(path, parse_dates=[DATE_COL]).sort_values(DATE_COL)
    return data

def make_features(history, date):
    history = list(map(float, history))
    if len(history) < 28:
        raise ValueError("At least 28 days of sales history are required.")
    return {"day": date.day, "month": date.month, "dayofweek": date.dayofweek,
            "dayofyear": date.dayofyear, "year": date.year,
            "lag_1": history[-1], "lag_7": history[-7], "lag_14": history[-14], "lag_28": history[-28],
            "rolling_mean_7": float(np.mean(history[-7:])), "rolling_mean_28": float(np.mean(history[-28:]))}

def forecast_next(model, daily, days=30):
    history = daily["Sales"].astype(float).tolist()
    last_date = pd.to_datetime(daily[DATE_COL]).max()
    if len(history) < 28:
        raise ValueError("Need at least 28 daily observations to forecast.")
    rows = []
    for i in range(1, days + 1):
        date = last_date + pd.Timedelta(days=i)
        x = pd.DataFrame([make_features(history, date)])[FEATURES]
        value = max(0.0, float(model.predict(x)[0]))
        rows.append({"Date": date, "Predicted_Sales": round(value, 2)})
        history.append(value)
    return pd.DataFrame(rows)

def load_model():
    path = MODELS / "sales_model.pkl"
    if not path.exists():
        raise FileNotFoundError("Run 05_model_training.py first to train the model.")
    saved = joblib.load(path)
    return saved["model"]
