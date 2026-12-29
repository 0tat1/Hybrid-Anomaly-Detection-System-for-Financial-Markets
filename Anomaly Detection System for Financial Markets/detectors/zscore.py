"""
Z-score anomaly detector for financial time series
"""

import pandas as pd
import numpy as np
import logging
from src.config import ZSCORE_WINDOW, ZSCORE_THRESHOLD

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def compute_zscore(series: pd.Series, window: int = ZSCORE_WINDOW) -> pd.Series:
    """
    Computes rolling Z-score for a time series

    Args:
        series: Input time series (e.g. returns)
        window: Rolling window size

    Returns:
        Series of Z-score values
    """
    rolling_mean = series.rolling(window=window).mean()
    rolling_std = series.rolling(window=window).std()

    zscore = (series - rolling_mean) / rolling_std
    return zscore


def detect_anomalies_zscore(
    df: pd.DataFrame,
    column: str = "returns",
    window: int = ZSCORE_WINDOW,
    threshold: float = ZSCORE_THRESHOLD
) -> pd.DataFrame:
    """
    Detects anomalies using rolling Z-score method

    Args:
        df: Preprocessed DataFrame with financial features
        column: Column to apply Z-score detection on
        window: Rolling window size (default from config)
        threshold: Anomaly threshold (default from config)

    Returns:
        DataFrame with added zscore and anomaly columns
    """
    if column not in df.columns:
        logger.error(f"Column '{column}' not found in DataFrame")
        return df

    result = df.copy()

    # Compute Z-score
    result["zscore"] = compute_zscore(result[column], window=window)

    # Flag anomalies
    result["zscore_anomaly"] = (result["zscore"].abs() > threshold).astype(int)

    # Direction of anomaly: +1 positive spike, -1 negative spike
    result["zscore_direction"] = np.where(
        result["zscore_anomaly"] == 1,
        np.sign(result["zscore"]),
        0
    )

    n_anomalies = result["zscore_anomaly"].sum()
    pct = n_anomalies / len(result) * 100
    logger.info(
        f"Z-score detector: {n_anomalies} anomalies detected "
        f"({pct:.2f}%) with threshold={threshold}, window={window}"
    )

    return result


def get_anomaly_dates(df: pd.DataFrame) -> pd.DatetimeIndex:
    """
    Returns dates where Z-score anomalies were detected

    Args:
        df: DataFrame with zscore_anomaly column

    Returns:
        DatetimeIndex of anomaly dates
    """
    if "zscore_anomaly" not in df.columns:
        logger.warning("No zscore_anomaly column found")
        return pd.DatetimeIndex([])

    return df[df["zscore_anomaly"] == 1].index


if __name__ == "__main__":
    from src.preprocessing import preprocess_all
    from src.config import ASSETS

    data = preprocess_all(ASSETS)

    for ticker, df in data.items():
        print(f"\n=== {ticker} ===")
        result = detect_anomalies_zscore(df)
        anomaly_dates = get_anomaly_dates(result)

        print(f"Total records: {len(result)}")
        print(f"Anomalies detected: {len(anomaly_dates)}")
        print(f"Anomaly rate: {len(anomaly_dates)/len(result)*100:.2f}%")

        if len(anomaly_dates) > 0:
            print(f"First 5 anomaly dates:")
            for date in anomaly_dates[:5]:
                zscore_val = result.loc[date, "zscore"]
                ret_val = result.loc[date, "returns"]
                print(f"  {date.date()} | Z-score: {zscore_val:.2f} | Return: {ret_val:.4f}")