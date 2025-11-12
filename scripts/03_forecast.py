import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error
from statsmodels.tsa.arima.model import ARIMA

from config import DATA_PROCESSED, FORECAST_HORIZON_WEEKS, ARIMA_ORDER

def naive_forecast(series: pd.Series, horizon: int) -> np.ndarray:
    """Repeat the last observed value; strong baseline for many weekly series."""
    if series.empty:
        return np.array([])
    return np.full(shape=horizon, fill_value=series.iloc[-1], dtype=float)

def run_arima(series: pd.Series, order=(1,1,1), horizon=8) -> np.ndarray:
    """ARIMA forecast; fallback to naive if series is too short or fails."""
    try:
        if len(series) < 16:
            return naive_forecast(series, horizon)
        model = ARIMA(series, order=order)
        result = model.fit()
        fc = result.forecast(steps=horizon)
        return np.asarray(fc, dtype=float)
    except Exception:
        return naive_forecast(series, horizon)

def mlr_forecast(df_sub: pd.DataFrame, horizon=8) -> np.ndarray:
    """
    Simple multivariate linear regression using time and exogenous covariates.
    Strategy: train on history; forecast horizon using last-known exogenous values (proxy).
    """
    df_sub = df_sub.copy()
    df_sub["t"] = (df_sub["Date"] - df_sub["Date"].min()).dt.days

    x_cols = ["t", "Temperature", "Fuel_Price", "CPI", "Unemployment", "Promotion", "Sales_Lag1", "Sales_MA4"]
    x_cols = [c for c in x_cols if c in df_sub.columns]
    if len(x_cols) == 0:
        # fallback if features missing
        return naive_forecast(df_sub["Weekly_Sales"], horizon)

    X = df_sub[x_cols].values
    y = df_sub["Weekly_Sales"].values
    if len(y) < 12:
        return naive_forecast(df_sub["Weekly_Sales"], horizon)

    lr = LinearRegression()
    lr.fit(X, y)

    last_date = df_sub["Date"].max()
    # Use last row's exogenous/derived values as a proxy; this is common in quick-turn demos
    last = df_sub.iloc[-1:][["Temperature","Fuel_Price","CPI","Unemployment","Promotion","Sales_Lag1","Sales_MA4"]].copy()
    last = last.reindex(columns=["Temperature","Fuel_Price","CPI","Unemployment","Promotion","Sales_Lag1","Sales_MA4"], fill_value=np.nan).fillna(method="ffill").fillna(0.0)
    future_rows = []
    for i in range(1, horizon+1):
        nd = last_date + pd.Timedelta(days=7*i)
        t = (nd - df_sub["Date"].min()).days
        row = [t] + last.values.flatten().tolist()
        # Align to x_cols (t first)
        # map the last vector to dict for flexibility
        mapping = {
            "Temperature": row[1], "Fuel_Price": row[2], "CPI": row[3],
            "Unemployment": row[4], "Promotion": row[5], "Sales_Lag1": row[6], "Sales_MA4": row[7]
        }
        vec = [t] + [mapping.get(c, 0.0) for c in ["Temperature","Fuel_Price","CPI","Unemployment","Promotion","Sales_Lag1","Sales_MA4"]]
        # Filter only features present in x_cols
        full = []
        for col in x_cols:
            if col == "t":
                full.append(t)
            else:
                full.append(mapping.get(col, 0.0))
        future_rows.append(full)

    Xf = np.array(future_rows, dtype=float)
    preds = lr.predict(Xf)
    return preds

def evaluate_and_save(df: pd.DataFrame, horizon=8):
    pairs = df[["Store","Dept"]].drop_duplicates().values.tolist()
    metrics, all_fc_rows = [], []

    for store, dept in pairs:
        sub = df[(df["Store"] == store) & (df["Dept"] == dept)].sort_values("Date").copy()
        if len(sub) < (horizon + 12):
            # skip very short series
            continue

        train = sub.iloc[:-horizon]
        test  = sub.iloc[-horizon:]

        # Baseline + models
        naive_fc = naive_forecast(train["Weekly_Sales"], horizon=horizon)
        arima_fc = run_arima(train["Weekly_Sales"], order=ARIMA_ORDER, horizon=horizon)
        mlr_fc   = mlr_forecast(train[["Date","Weekly_Sales","Temperature","Fuel_Price","CPI","Unemployment","Promotion","Sales_Lag1","Sales_MA4"]], horizon=horizon)

        # Metrics
        y_true = test["Weekly_Sales"].to_numpy(dtype=float)
        mae_naive = mean_absolute_error(y_true, naive_fc)
        mae_arima = mean_absolute_error(y_true, arima_fc)
        mae_mlr   = mean_absolute_error(y_true, mlr_fc)

        mape_naive = mean_absolute_percentage_error(y_true, naive_fc)
        mape_arima = mean_absolute_percentage_error(y_true, arima_fc)
        mape_mlr   = mean_absolute_percentage_error(y_true, mlr_fc)

        imp_arima = (mae_naive - mae_arima) / mae_naive * 100 if mae_naive > 0 else 0.0
        imp_mlr   = (mae_naive - mae_mlr)   / mae_naive * 100 if mae_naive > 0 else 0.0

        metrics.append({
            "Store": store, "Dept": dept,
            "MAE_Naive": mae_naive, "MAE_ARIMA": mae_arima, "MAE_MLR": mae_mlr,
            "MAPE_Naive": mape_naive, "MAPE_ARIMA": mape_arima, "MAPE_MLR": mape_mlr,
            "Improvement_ARIMA_%": imp_arima, "Improvement_MLR_%": imp_mlr
        })

        # row-wise forecasts aligned to test dates
        for i, (_, row) in enumerate(test.iterrows()):
            all_fc_rows.append({
                "Store": store, "Dept": dept, "Date": row["Date"],
                "Actual": float(row["Weekly_Sales"]),
                "Naive_FC": float(naive_fc[i]),
                "ARIMA_FC": float(arima_fc[i]),
                "MLR_FC": float(mlr_fc[i])
            })

    met_df = pd.DataFrame(metrics)
    fc_df  = pd.DataFrame(all_fc_rows)

    met_path = DATA_PROCESSED / "metrics.csv"
    fc_path  = DATA_PROCESSED / "forecasts.csv"
    met_df.to_csv(met_path, index=False)
    fc_df.to_csv(fc_path, index=False)
    print(f"[OK] Wrote {met_path} ({len(met_df):,} rows)")
    print(f"[OK] Wrote {fc_path} ({len(fc_df):,} rows)")

def main():
    df = pd.read_csv(DATA_PROCESSED / "sales_clean.csv", parse_dates=["Date"])
    evaluate_and_save(df, horizon=FORECAST_HORIZON_WEEKS)

if __name__ == "__main__":
    main()
