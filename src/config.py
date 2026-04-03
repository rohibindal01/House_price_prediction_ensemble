from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

KAGGLE_COMPETITION = "house-prices-advanced-regression-techniques"
TRAIN_FILE = DATA_DIR / "train.csv"
TEST_FILE = DATA_DIR / "test.csv"
SAMPLE_SUBMISSION_FILE = DATA_DIR / "sample_submission.csv"
MODEL_FILE = MODELS_DIR / "best_model.joblib"
SCORES_FILE = OUTPUTS_DIR / "model_scores.csv"
SUBMISSION_FILE = OUTPUTS_DIR / "submission.csv"
TARGET_COLUMN = "SalePrice"
ID_COLUMN = "Id"
RANDOM_STATE = 42
N_SPLITS = 5
