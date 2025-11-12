from pathlib import Path

# Base directories
BASE_DIR = Path(__file__).resolve().parent
DATA_RAW = BASE_DIR / "data" / "raw"
DATA_PROCESSED = BASE_DIR / "data" / "processed"
VISUALS_DIR = BASE_DIR / "visuals"

# Create folders if missing
for d in (DATA_RAW, DATA_PROCESSED, VISUALS_DIR):
    d.mkdir(parents=True, exist_ok=True)

# Forecasting parameters
FORECAST_HORIZON_WEEKS = 8  # last 8 weeks test horizon
ARIMA_ORDER = (1, 1, 1)     # safe default
RANDOM_SEED = 42            # reproducibility
