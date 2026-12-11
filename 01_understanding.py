from common import DATA, DATE_COL, SALES_COL
import pandas as pd

print("SALES DATA UNDERSTANDING")
if not DATA.exists():
    raise FileNotFoundError(f"Dataset not found: {DATA}")
data = pd.read_csv(DATA)
print("\nFirst five rows:\n", data.head().to_string(index=False))
print("\nLast five rows:\n", data.tail().to_string(index=False))
print("\nShape:", data.shape)
print("\nColumns:", data.columns.tolist())
print("\nData types:\n", data.dtypes)
print("\nMissing values:\n", data.isna().sum())
print("\nDuplicate rows:", data.duplicated().sum())
dates = pd.to_datetime(data[DATE_COL], errors="coerce")
sales = pd.to_numeric(data[SALES_COL], errors="coerce")
print("\nDate range:", dates.min(), "to", dates.max())
print("\nSales statistics:\n", sales.describe())
