from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
REPORTS_DIR = ROOT / "reports"
BASELINE_PATH = ROOT / "artifacts" / "baseline.joblib"
MODEL_DIR = ROOT / "artifacts" / "distilbert"

SEED = 42
VAL_FRACTION = 0.1
MAX_LENGTH = 96

# Queries the model is unsure about go to a person. The confidence cut-off is
# chosen on validation data so that accepted predictions reach this accuracy.
TARGET_ACCEPTED_ACCURACY = 0.97
