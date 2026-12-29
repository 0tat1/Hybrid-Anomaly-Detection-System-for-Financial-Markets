# src/config.py
import os
from datetime import datetime
from dotenv import load_dotenv
load_dotenv()

# === Шляхи ===
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
RAW_DATA_DIR = os.path.join(DATA_DIR, "raw")
PROCESSED_DATA_DIR = os.path.join(DATA_DIR, "processed")
MODELS_DIR = os.path.join(BASE_DIR, "models")

# === Дані ===
ASSETS = ["BZ=F", "HO=F", "RB=F", "NG=F", "UAH=X"]
START_DATE = "2020-01-01"
END_DATE = datetime.today().strftime("%Y-%m-%d")

# === Параметри детекторів ===
ZSCORE_WINDOW = 30
ZSCORE_THRESHOLD = 3.0
EWMA_ALPHA = 0.1
EWMA_THRESHOLD = 2.0
ISOLATION_FOREST_CONTAMINATION = 0.05

# === Параметри прогнозування ===
ARIMA_ORDER = (1, 1, 1)
FORECAST_HORIZON = 5

# === LLM — Google Gemini (безкоштовно) ===
# Отримати ключ: aistudio.google.com → Get API Key (без картки)
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
LLM_MODEL = "gemini-2.0-flash-lite"

MAX_LLM_CALLS_PER_DAY = 50

# === Fusion ===
MIN_DETECTORS_AGREE = 2

DETECTOR_WEIGHTS = {
    "zscore_anomaly": 0.25,
    "ewma_anomaly":   0.10,
    "if_anomaly":     0.25,
    "cusum_anomaly":  0.40,
}
WEIGHTED_CONSENSUS_THRESHOLD = 0.45

# === Інше ===
RANDOM_SEED = 42
DATA_INTERVAL = "1d"
MAX_DAILY_CHANGE = 0.5
ML_LOOKBACK_DAYS = 30
DATA_PERIOD_DAYS = 365
VOLATILITY_WINDOW = 20