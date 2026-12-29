"""
Isolation Forest anomaly detector for financial time series
"""

import pandas as pd
import numpy as np
import logging
from sklearn.ensemble import IsolationForest
from src.config import ISOLATION_FOREST_CONTAMINATION, RANDOM_SEED

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Feature columns used for Isolation Forest
FEATURE_COLS = [
    "returns",
    "log_returns",
    "volatility",
    "daily_range",
    "close_position",
]


def detect_anomalies_isolation_forest(
    df: pd.DataFrame,
    contamination: float = ISOLATION_FOREST_CONTAMINATION,
    n_estimators: int = 100,
    feature_cols: list = None
) -> pd.DataFrame:
    """
    Detects anomalies using Isolation Forest algorithm

    Args:
        df: Preprocessed DataFrame with financial features
        contamination: Expected proportion of anomalies (default from config)
        n_estimators: Number of isolation trees
        feature_cols: List of feature columns to use

    Returns:
        DataFrame with added isolation forest anomaly columns
    """
    if feature_cols is None:
        feature_cols = FEATURE_COLS

    # Use only available columns
    available = [c for c in feature_cols if c in df.columns]
    if "volume_ratio" in df.columns:
        available.append("volume_ratio")

    if len(available) == 0:
        logger.error("No feature columns available for Isolation Forest")
        return df

    result = df.copy()

    # Prepare feature matrix
    X = result[available].copy()

    # Drop rows with NaN
    valid_mask = X.notna().all(axis=1)
    X_valid = X[valid_mask]

    if len(X_valid) == 0:
        logger.error("No valid rows for Isolation Forest")
        return df

    # Train Isolation Forest
    model = IsolationForest(
        n_estimators=n_estimators,
        contamination=contamination,
        random_state=RANDOM_SEED,
        n_jobs=-1
    )
    model.fit(X_valid)

    # Predict: -1 = anomaly, 1 = normal
    predictions = model.predict(X_valid)
    scores = model.score_samples(X_valid)

    # Map to 0/1 anomaly flag
    result.loc[valid_mask, "if_anomaly"] = (predictions == -1).astype(int)
    result.loc[~valid_mask, "if_anomaly"] = 0

    # Anomaly score (lower = more anomalous)
    result.loc[valid_mask, "if_score"] = scores
    result.loc[~valid_mask, "if_score"] = 0.0

    result["if_anomaly"] = result["if_anomaly"].astype(int)

    n_anomalies = result["if_anomaly"].sum()
    pct = n_anomalies / len(result) * 100
    logger.info(
        f"Isolation Forest: {n_anomalies} anomalies detected "
        f"({pct:.2f}%) with contamination={contamination}, "
        f"features={available}"
    )

    return result


def get_anomaly_dates_if(df: pd.DataFrame) -> pd.DatetimeIndex:
    """
    Returns dates where Isolation Forest anomalies were detected

    Args:
        df: DataFrame with if_anomaly column

    Returns:
        DatetimeIndex of anomaly dates
    """
    if "if_anomaly" not in df.columns:
        logger.warning("No if_anomaly column found")
        return pd.DatetimeIndex([])

    return df[df["if_anomaly"] == 1].index


if __name__ == "__main__":
    from src.preprocessing import preprocess_all
    from src.config import ASSETS
    from detectors.zscore import detect_anomalies_zscore, get_anomaly_dates
    from detectors.ewma import detect_anomalies_ewma, get_anomaly_dates_ewma

    data = preprocess_all(ASSETS)

    for ticker, df in data.items():
        print(f"\n=== {ticker} ===")

        # Run all three detectors
        zs = detect_anomalies_zscore(df)
        zs_dates = get_anomaly_dates(zs)

        ew = detect_anomalies_ewma(df)
        ew_dates = get_anomaly_dates_ewma(ew)

        if_result = detect_anomalies_isolation_forest(df)
        if_dates = get_anomaly_dates_if(if_result)

        print(f"Z-score anomalies:          {len(zs_dates)}")
        print(f"EWMA anomalies:             {len(ew_dates)}")
        print(f"Isolation Forest anomalies: {len(if_dates)}")

        # Consensus: detected by at least 2 detectors
        all_dates = list(zs_dates) + list(ew_dates) + list(if_dates)
        date_counts = pd.Series(all_dates).value_counts()
        consensus = date_counts[date_counts >= 2].index.sort_values()

        print(f"Consensus anomalies (>=2 detectors): {len(consensus)}")
        if len(consensus) > 0:
            print("Top consensus anomaly dates:")
            for date in consensus[:5]:
                count = date_counts[date]
                ret = df.loc[date, "returns"] if date in df.index else None
                print(f"  {pd.Timestamp(date).date()} | Detectors agreed: {count} | Return: {ret:.4f}" if ret is not None else f"  {pd.Timestamp(date).date()} | Detectors agreed: {count}")