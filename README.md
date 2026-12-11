# Sales Forecasting Project

An end-to-end beginner project using the supplied sales transaction data. It cleans the data, explores revenue patterns, saves charts, trains a time-aware Random Forest model, and presents a dashboard in Streamlit.

## Dataset fields used

The supplied CSV uses `Sale_Date` and `Sales_Amount` rather than the reference document's `Order Date` and `Sales`. The project is adapted to the actual columns. Other fields used include `Quantity_Sold`, `Product_Category`, `Region`, `Unit_Cost`, and `Unit_Price`.

## Project layout

- `dataset/sales_data.csv`: source dataset
- `output/`: cleaned data, summaries, forecasts, model metrics
- `graphs/`: PNG visualizations
- `models/sales_model.pkl`: trained model
- `01_understanding.py` through `06_test_prediction.py`: ordered pipeline
- `common.py`: shared data and forecast helpers
- `app.py`: interactive dashboard

## Setup and run (Windows PowerShell)

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python 01_understanding.py
python 02_cleaning.py
python 03_eda.py
python 04_visualization.py
python 05_model_training.py
python 06_test_prediction.py
python -m streamlit run app.py
```

Open the local URL printed by Streamlit (usually `http://localhost:8501`). Run commands from this project directory. The dashboard requires the pipeline outputs and trained model above.

## Visualizations

The visualization step creates daily sales, monthly sales, category sales, region sales, sales representative sales, sales channel sales, and 30-day rolling-average charts where applicable.

## Forecast and limitations

The model aggregates transaction revenue by calendar day, fills days without sales with zero, and uses date features, lagged revenue, and rolling averages. It uses an 80/20 chronological holdout for evaluation, then forecasts the next 30 days recursively. MAE and RMSE are in the dataset's sales units. This is an educational estimate: the small, short dataset may not represent future seasonality and the model does not know about promotions, holidays, stock, or market changes. Gross profit shown is an estimate based on unit price less unit cost multiplied by quantity.
