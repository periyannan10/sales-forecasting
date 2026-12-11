import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from common import load_daily, FEATURES, MODELS, OUTPUT, DATE_COL

daily = load_daily()
data = daily.copy()
for key, value in {"day": data[DATE_COL].dt.day, "month": data[DATE_COL].dt.month, "dayofweek": data[DATE_COL].dt.dayofweek, "dayofyear": data[DATE_COL].dt.dayofyear, "year": data[DATE_COL].dt.year}.items(): data[key] = value
data["lag_1"] = data["Sales"].shift(1)
data["lag_7"] = data["Sales"].shift(7)
data["lag_14"] = data["Sales"].shift(14)
data["lag_28"] = data["Sales"].shift(28)
data["rolling_mean_7"] = data["Sales"].shift(1).rolling(7).mean()
data["rolling_mean_28"] = data["Sales"].shift(1).rolling(28).mean()
data = data.dropna().reset_index(drop=True)
if len(data) < 40: raise ValueError("Not enough history after feature creation; need at least 68 calendar days.")
split = max(1, int(len(data) * .8))
X_train, X_test = data[FEATURES].iloc[:split], data[FEATURES].iloc[split:]
y_train, y_test = data["Sales"].iloc[:split], data["Sales"].iloc[split:]
if len(X_test) == 0: raise ValueError("Not enough rows for a chronological test set.")
model = RandomForestRegressor(n_estimators=60, min_samples_leaf=2, random_state=42, n_jobs=1)
model.fit(X_train, y_train)
pred = model.predict(X_test)
mae = mean_absolute_error(y_test, pred)
rmse = np.sqrt(mean_squared_error(y_test, pred))
r2 = r2_score(y_test, pred) if len(y_test) > 1 else float("nan")
metrics = pd.DataFrame([{"MAE": mae, "RMSE": rmse, "R2": r2, "Test_Days": len(y_test), "Train_Days": len(y_train)}])
OUTPUT.mkdir(exist_ok=True); MODELS.mkdir(exist_ok=True)
metrics.to_csv(OUTPUT / "model_metrics.csv", index=False)
joblib.dump({"model": model, "features": FEATURES, "metrics": metrics.iloc[0].to_dict()}, MODELS / "sales_model.pkl")
print("Chronological holdout evaluation (one-step-ahead):")
print(metrics.to_string(index=False))
print("Saved model and metrics.")

