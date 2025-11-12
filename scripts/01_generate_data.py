"""
Generates a realistic weekly retail dataset with exogenous covariates.
Output: data/raw/sales_raw.csv
"""

from datetime import datetime, timedelta
import numpy as np
import pandas as pd
from config import DATA_RAW, RANDOM_SEED

def generate_data(
    start_date="2023-01-01",
    weeks=104,           # ~2 years
    stores=(1, 2),
    depts=(1, 2, 3)
) -> pd.DataFrame:
    rng = np.random.default_rng(RANDOM_SEED)
    start = datetime.fromisoformat(start_date)
    dates = [start + timedelta(weeks=i) for i in range(weeks)]

    rows = []
    for store in stores:
        for dept in depts:
            base_level = 2000 + 250 * store + 150 * dept
            for i, dt in enumerate(dates):
                week_of_year = int(dt.strftime("%V"))
                # seasonality (annual) + holiday bump on weeks 48–52
                seasonal = 250 * np.sin(2 * np.pi * (i / 52)) + (200 if 48 <= week_of_year <= 52 else 0)

                # exogenous
                temperature = 20 + 10 * np.sin(2 * np.pi * (i / 52) + store) + rng.normal(0, 1.2)
                fuel_price = 90 + 0.05 * i + rng.normal(0, 0.6)
                cpi = 160 + 0.08 * i + rng.normal(0, 0.5)
                unemployment = 6.0 + 0.002 * np.cos(i / 10) + rng.normal(0, 0.05)
                promo = 1 if week_of_year in (12, 26, 40, 52) else 0

                noise = rng.normal(0, 120)
                weekly_sales = (
                    base_level + seasonal
                    + (-3 * temperature) + (-1.5 * fuel_price) + (2 * cpi)
                    + (-20 * unemployment) + (150 * promo)
                    + noise
                )
                weekly_sales = max(500, weekly_sales)  # clamp lower bound

                rows.append({
                    "Store": store,
                    "Dept": dept,
                    "Date": dt.date().isoformat(),
                    "Weekly_Sales": float(weekly_sales),
                    "Temperature": float(temperature),
                    "Fuel_Price": float(fuel_price),
                    "CPI": float(cpi),
                    "Unemployment": float(unemployment),
                    "Promotion": int(promo)
                })

    return pd.DataFrame(rows)

def main():
    df = generate_data()
    out = DATA_RAW / "sales_raw.csv"
    df.to_csv(out, index=False)
    print(f"[OK] Wrote {out} ({len(df):,} rows)")

if __name__ == "__main__":
    main()
