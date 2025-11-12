"""
ETL: clean, add features (time, lag, rolling mean).
Output: data/processed/sales_clean.csv
"""

import pandas as pd
from config import DATA_RAW, DATA_PROCESSED

def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["Date"] = pd.to_datetime(df["Date"])
    df["Year"] = df["Date"].dt.year
    df["Month"] = df["Date"].dt.month
    df["Week"] = df["Date"].dt.isocalendar().week.astype(int)
    df["Quarter"] = df["Date"].dt.quarter

    # Sort for group-wise time operations
    df = df.sort_values(["Store", "Dept", "Date"]).reset_index(drop=True)

    # Safe lag & rolling using transform (avoids index alignment issues)
    df["Sales_Lag1"] = (
        df.groupby(["Store", "Dept"])["Weekly_Sales"].shift(1)
    )
    df["Sales_MA4"] = (
        df.groupby(["Store", "Dept"])["Weekly_Sales"]
          .transform(lambda s: s.rolling(window=4, min_periods=1).mean())
    )
    return df

def main():
    raw_path = DATA_RAW / "sales_raw.csv"
    df = pd.read_csv(raw_path)
    # Basic cleaning
    df = df.dropna(subset=["Weekly_Sales"]).copy()
    df = add_time_features(df)

    out = DATA_PROCESSED / "sales_clean.csv"
    df.to_csv(out, index=False)
    print(f"[OK] Wrote {out} ({len(df):,} rows)")

if __name__ == "__main__":
    main()
