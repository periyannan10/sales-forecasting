from pathlib import Path
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from common import OUTPUT, GRAPHS, MODELS, DATE_COL, SALES_COL, load_daily, load_model, forecast_next

st.set_page_config(page_title="Sales Forecasting Dashboard", page_icon="📊", layout="wide")
st.title("📊 Sales Forecasting Dashboard")
st.caption("Historical sales analysis and a 30-day machine-learning forecast")
needed = [OUTPUT / "cleaned_sales.csv", OUTPUT / "daily_sales.csv", OUTPUT / "monthly_sales.csv", MODELS / "sales_model.pkl"]
missing = [str(p.name) for p in needed if not p.exists()]
if missing:
    st.error("Project outputs are missing: " + ", ".join(missing) + ". Run scripts 01 through 06 in order.")
    st.stop()

raw = pd.read_csv(OUTPUT / "cleaned_sales.csv", parse_dates=[DATE_COL])
daily = load_daily()
monthly = pd.read_csv(OUTPUT / "monthly_sales.csv", parse_dates=["Month"])
model = load_model()

revenue = raw[SALES_COL].sum()
transactions = len(raw)
quantity = raw["Quantity_Sold"].sum() if "Quantity_Sold" in raw else 0
profit = ((raw["Unit_Price"] - raw["Unit_Cost"]) * raw["Quantity_Sold"]).sum() if all(c in raw for c in ["Unit_Price", "Unit_Cost", "Quantity_Sold"]) else None
c1, c2, c3, c4 = st.columns(4)
c1.metric("Total revenue", f"{revenue:,.2f}")
c2.metric("Transactions", f"{transactions:,}")
c3.metric("Units sold", f"{quantity:,.0f}")
c4.metric("Estimated gross profit", f"{profit:,.2f}" if profit is not None else "Unavailable")
st.caption("Gross profit is estimated from (unit price − unit cost) × quantity; it does not account for overhead or returns.")

st.subheader("Sales over time")
left, right = st.columns(2)
with left:
    st.line_chart(monthly.set_index("Month")["Sales"], height=320)
with right:
    st.line_chart(daily.set_index(DATE_COL)["Sales"].rolling(14, min_periods=1).mean(), height=320)
    st.caption("14-day moving average smooths daily variation.")

cols = st.columns(2)
for slot, column, heading in [(cols[0], "Product_Category", "Revenue by category"), (cols[1], "Region", "Revenue by region")]:
    if column in raw:
        summary = raw.groupby(column, dropna=False)[SALES_COL].sum().sort_values()
        with slot:
            fig, ax = plt.subplots(figsize=(7, 4))
            sns.barplot(x=summary.values, y=summary.index.astype(str), ax=ax, color="#4676b9")
            ax.set(title=heading, xlabel="Sales amount", ylabel="")
            st.pyplot(fig, clear_figure=True)
            plt.close(fig)

st.subheader("30-day sales forecast")
try:
    forecast = forecast_next(model, daily, 30)
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(forecast["Date"], forecast["Predicted_Sales"], marker="o", color="#e27a3f")
    ax.set(title="Predicted daily revenue", xlabel="Date", ylabel="Predicted sales")
    fig.autofmt_xdate()
    st.pyplot(fig, clear_figure=True)
    plt.close(fig)
    st.metric("Predicted revenue over next 30 days", f"{forecast['Predicted_Sales'].sum():,.2f}")
    st.dataframe(forecast, use_container_width=True, hide_index=True)
    st.download_button("Download forecast CSV", forecast.to_csv(index=False), "next_30_days_forecast.csv", "text/csv")
except (ValueError, FileNotFoundError) as exc:
    st.warning(str(exc))

with st.expander("Explore the cleaned transaction data"):
    st.dataframe(raw, use_container_width=True, hide_index=True)
st.caption("Educational forecast based on historical daily revenue. It does not include holidays, promotions, inventory, or other external factors.")
