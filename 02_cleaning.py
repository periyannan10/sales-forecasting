import pandas as pd
from common import DATA, OUTPUT, DATE_COL, SALES_COL

OUTPUT.mkdir(exist_ok=True)
data = pd.read_csv(DATA)
before = len(data)
data = data.drop_duplicates().copy()
data[DATE_COL] = pd.to_datetime(data[DATE_COL], errors="coerce")
for col in [SALES_COL, "Quantity_Sold", "Unit_Cost", "Unit_Price", "Discount"]:
    if col in data.columns:
        data[col] = pd.to_numeric(data[col], errors="coerce")
data = data.dropna(subset=[DATE_COL, SALES_COL])
data = data[data[SALES_COL] >= 0].copy()
data.to_csv(OUTPUT / "cleaned_sales.csv", index=False)
print(f"Rows before: {before:,}; after cleaning: {len(data):,}")
print("Saved", OUTPUT / "cleaned_sales.csv")
