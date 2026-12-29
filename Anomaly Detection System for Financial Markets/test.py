# test_cnn_lstm.py
import warnings, os
warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

from src.preprocessing import preprocess_all
from src.data_loader import fetch_nbu_usd_uah, add_uah_features
from sentiment_analyzer import build_sentiment_series
from models.cnn_lstm import run_cnn_lstm_pipeline, FEATURES
from src.config import FORECAST_HORIZON

# Завантажуємо дані
data = preprocess_all(["BZ=F"])
df   = data["BZ=F"]

# Додаємо UAH курс від НБУ
print("Завантажуємо курс НБУ...")
nbu_df = fetch_nbu_usd_uah()
df     = add_uah_features(df, nbu_df)
print(f"UAH features: {[c for c in df.columns if 'uah' in c or 'price' in c]}")

# Sentiment
sentiment = build_sentiment_series("BZ=F", df.index, use_gdelt=False)

# CNN-LSTM з розширеними ознаками включно з UAH
extended_features = FEATURES + ["uah_returns", "uah_volatility"]

model, forecast, metrics, history, scaler, feat_cols = run_cnn_lstm_pipeline(
    df,
    ticker="BZ=F",
    sentiment=sentiment,
    feature_cols=extended_features,
)

print("\n" + "="*55)
print("CNN-LSTM + UAH + SENTIMENT  —  BZ=F")
print("="*55)
print(f"Features:        {feat_cols}")
print(f"MAE:             {metrics['mae']:.6f}")
print(f"RMSE:            {metrics['rmse']:.6f}")
print(f"Directional Acc: {metrics['da']:.2%}")
print(f"Test samples:    {metrics['test_samples']}")
print(f"\nForecast D+1..D+{FORECAST_HORIZON}:")
for i, v in enumerate(forecast.values, 1):
    print(f"  D+{i}: {v:+.6f} {'↑' if v > 0 else '↓'}")
print("="*55)