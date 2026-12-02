"""Configuration settings for the NNDSS Disease Surveillance system."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
DEFAULT_DATASET_PATH = RAW_DATA_DIR / "nndss_weekly_dataset.csv"

STORAGE_DIR = BASE_DIR / "storage"
PROCESSED_CSV_DIR = STORAGE_DIR / "processed_csv"
GENERATED_REPORTS_DIR = STORAGE_DIR / "reports"

# Anomaly detection defaults
DEFAULT_ZSCORE_THRESHOLD = 2.0
DEFAULT_MIN_BASELINE_WEEKS = 4
DEFAULT_ROLLING_WINDOW = 6
