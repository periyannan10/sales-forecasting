import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from common import OUTPUT, GRAPHS, DATE_COL

GRAPHS.mkdir(exist_ok=True)
sns.set_theme(style="whitegrid", palette="deep")
daily = pd.read_csv(OUTPUT / "daily_sales.csv", parse_dates=[DATE_COL])
monthly = pd.read_csv(OUTPUT / "monthly_sales.csv", parse_dates=["Month"])

def save(name):
    plt.tight_layout()
    plt.savefig(GRAPHS / name, dpi=180, bbox_inches="tight")
    plt.close()

plt.figure(figsize=(12, 4))
sns.lineplot(data=daily, x=DATE_COL, y="Sales", linewidth=1)
plt.title("Daily Sales Revenue"); plt.xlabel("Date"); plt.ylabel("Sales amount"); save("daily_sales.png")

plt.figure(figsize=(12, 4))
sns.lineplot(data=monthly, x="Month", y="Sales", marker="o")
plt.title("Monthly Sales Revenue"); plt.xlabel("Month"); plt.ylabel("Sales amount"); plt.xticks(rotation=45); save("monthly_sales.png")

for col, filename, title in [("Product_Category", "category_sales.png", "Sales by Product Category"), ("Region", "region_sales.png", "Sales by Region"), ("Sales_Rep", "sales_rep_sales.png", "Sales by Representative"), ("Sales_Channel", "channel_sales.png", "Sales by Channel")]:
    path = OUTPUT / (col.lower().replace("product_", "") + "_sales.csv")
    if col == "Product_Category": path = OUTPUT / "category_sales.csv"
    if col == "Sales_Channel": path = OUTPUT / "channel_sales.csv"
    if path.exists():
        table = pd.read_csv(path).sort_values("Sales", ascending=True)
        plt.figure(figsize=(9, max(4, len(table) * .4)))
        sns.barplot(data=table, y=col, x="Sales", color=sns.color_palette()[0])
        plt.title(title); plt.xlabel("Sales amount"); plt.ylabel(""); save(filename)

plt.figure(figsize=(12, 4))
trend = daily.assign(Rolling_30_Day=daily["Sales"].rolling(30, min_periods=1).mean())
sns.lineplot(data=trend, x=DATE_COL, y="Rolling_30_Day", color="darkorange")
plt.title("30-Day Rolling Average Sales"); plt.xlabel("Date"); plt.ylabel("Average daily sales"); save("sales_trend.png")
print("Graphs saved in", GRAPHS)
