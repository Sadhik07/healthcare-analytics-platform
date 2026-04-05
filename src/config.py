from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"

RAW_DATA_PATH = DATA_DIR / "ambulatory_visits.csv"
SUMMARY_DATA_PATH = DATA_DIR / "healthcare_analytics_summary.csv"

READMISSION_MODEL_PATH = MODEL_DIR / "readmission_model.joblib"
COST_MODEL_PATH = MODEL_DIR / "cost_model.joblib"
METRICS_PATH = MODEL_DIR / "metrics.json"
