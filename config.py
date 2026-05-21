from pathlib import Path

ROOT = Path(__file__).resolve().parent
ARTIFACTS_DIR = ROOT / "artifacts"

SYMBOL = "DIS"
START_DATE = "2018-01-01"
END_DATE = "2024-07-20"

LOOKBACK = 60
TRAIN_RATIO = 0.8

LSTM_UNITS = 50
EPOCHS = 40
BATCH_SIZE = 32

MODEL_PATH = ARTIFACTS_DIR / "lstm_model.keras"
SCALER_PATH = ARTIFACTS_DIR / "scaler.joblib"
META_PATH = ARTIFACTS_DIR / "model_meta.json"
