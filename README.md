# Supply Chain Optimization Dashboard

Forecast weekly SKU demand with ARIMA + Multivariate Regression, compare to a naive baseline, and visualize results in a Streamlit dashboard. Built for Supply Chain Analytics: forecasting, regression, ETL, and storytelling.

## 🧱 Tech
- Python: pandas, numpy, statsmodels, scikit-learn
- Forecast: ARIMA(1,1,1), Linear Regression (exogenous)
- Dashboard: Streamlit
- Data: synthetic weekly data (stores × departments)

## 🚀 Quickstart
```bash
python -m venv .venv
# activate, then:
pip install -r requirements.txt
python scripts/01_generate_data.py
python scripts/02_etl.py
python scripts/03_forecast.py
streamlit run scripts/04_dashboard.py
```

## 📂 Outputs

* `data/processed/sales_clean.csv`
* `data/processed/forecasts.csv`
* `data/processed/metrics.csv` (MAE/MAPE + % improvement vs naive)

## 📈 Notes

* Replace `data/raw/sales_raw.csv` with your retail dataset to go from demo → real use.
* Extend with grid search, Prophet, or LightGBM for improved accuracy.
