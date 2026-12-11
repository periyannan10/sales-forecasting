import pandas as pd
from common import OUTPUT, DATE_COL, SALES_COL

src = OUTPUT / "cleaned_sales.csv"
if not src.exists():
    raise FileNotFoundError("Run 02_cleaning.py first")
data = pd.read_csv(src, parse_dates=[DATE_COL])
OUTPUT.mkdir(exist_ok=True)
print("BUSINESS SUMMARY")
print(f"Revenue: {data[SALES_COL].sum():,.2f}")
print(f"Transactions: {len(data):,}")
if "Quantity_Sold" in data: print(f"Quantity sold: {data['Quantity_Sold'].sum():,.0f}")
if "Unit_Cost" in data and "Quantity_Sold" in data:
    profit = (data["Unit_Price"] - data["Unit_Cost"]) * data["Quantity_Sold"] if "Unit_Price" in data else None
    if profit is not None: print(f"Estimated gross profit: {profit.sum():,.2f}")
for column, filename in [("Product_Category", "category_sales.csv"), ("Region", "region_sales.csv"), ("Sales_Rep", "sales_rep_sales.csv"), ("Sales_Channel", "channel_sales.csv")]:
    if column in data:
        grouped = data.groupby(column, dropna=False)[SALES_COL].sum().sort_values(ascending=False).rename("Sales").reset_index()
        grouped.to_csv(OUTPUT / filename, index=False)
        print(f"\nSales by {column}:\n{grouped.to_string(index=False)}")
daily = data.groupby(data[DATE_COL].dt.normalize())[SALES_COL].sum().rename("Sales")
calendar = pd.date_range(daily.index.min(), daily.index.max(), freq="D")
daily = daily.reindex(calendar, fill_value=0).rename_axis(DATE_COL).reset_index()
daily.to_csv(OUTPUT / "daily_sales.csv", index=False)
monthly = daily.set_index(DATE_COL)["Sales"].resample("MS").sum().rename_axis("Month").reset_index()
monthly.to_csv(OUTPUT / "monthly_sales.csv", index=False)
print(f"\nDaily series: {len(daily)} days; {daily[DATE_COL].min().date()} to {daily[DATE_COL].max().date()}")
print("Saved daily_sales.csv and monthly_sales.csv")
