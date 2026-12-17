"""All project constants in one place."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"

SEED = 42

# Turkey and surroundings
REGION = {"lat_min": 35.0, "lat_max": 43.0, "lon_min": 25.0, "lon_max": 45.0}

# Download period and minimum magnitude
DOWNLOAD_START = "1990-01-01"
DOWNLOAD_END = "2026-12-17"
DOWNLOAD_MIN_MAG = 2.0

# Selected catalog: EMSC (Mc <= 3.2 since 2000; USGS has Mc 4.2-4.7 after 2009)
CATALOG = "emsc"

# Start of the history used for features (must be >= 365 days before TRAIN_START)
HISTORY_START = "2000-01-01"
# Minimum magnitude for feature counts (completeness magnitude), chosen in 02_clean_eda:
# EMSC yearly MAXC Mc <= 3.2 since 2000; b-value is stable (~1.1) above 3.0.
FEATURE_MC = 3.2

# Forecasting task
CELL_DEG = 1.0        # 1° x 1° cells
TARGET_MAG = 4.0      # target: M >= 4.0
HORIZON_DAYS = 7      # within the next 7 days

# Time-based split
TRAIN_START = "2005-01-01"
VALID_START = "2016-01-01"
TEST_START = "2020-01-01"
