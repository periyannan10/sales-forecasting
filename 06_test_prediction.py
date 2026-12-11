from common import load_daily, load_model, forecast_next, OUTPUT

daily = load_daily()
forecast = forecast_next(load_model(), daily, days=30)
forecast.to_csv(OUTPUT / "next_30_days_forecast.csv", index=False)
print(forecast.to_string(index=False))
print(f"\n30-day forecast total: {forecast['Predicted_Sales'].sum():,.2f}")
print("Saved", OUTPUT / "next_30_days_forecast.csv")
