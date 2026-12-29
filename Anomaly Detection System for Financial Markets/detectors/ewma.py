"""
EWMA (Exponentially Weighted Moving Average) anomaly detector
"""

import pandas as pd
import numpy as np
import logging
from src.config import EWMA_ALPHA, EWMA_THRESHOLD

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def compute_ewma(
    series: pd.Series,
    alpha: float = EWMA_ALPHA
) -> tuple:
    """
    Computes EWMA mean and std for a time series

    Args:
        series: Input time series
        alpha: Smoothing parameter (0 < alpha < 1)

    Returns:
        Tuple of (ewma_mean, ewma_std) Series
    """
    ewma_mean = series.ewm(alpha=alpha, adjust=False).mean()
    ewma_var = series.ewm(alpha=alpha, adjust=False).var()
    ewma_std = np.sqrt(ewma_var)

    return ewma_mean, ewma_std


def detect_anomalies_ewma(
    df: pd.DataFrame,
    column: str = "returns",
    alpha: float = EWMA_ALPHA,
    threshold: float = EWMA_THRESHOLD
) -> pd.DataFrame:
    """
    Detects anomalies using EWMA method

    Args:
        df: Preprocessed DataFrame with financial features
        column: Column to apply EWMA detection on
        alpha: Smoothing parameter (default from config)
        threshold: Anomaly threshold (default from config)

    Returns:
        DataFrame with added ewma and anomaly columns
    """
    if column not in df.columns:
        logger.error(f"Column '{column}' not found in DataFrame")
        return df

    result = df.copy()

    # Compute EWMA mean and std
    ewma_mean, ewma_std = compute_ewma(result[column], alpha=alpha)
    result["ewma_mean"] = ewma_mean
    result["ewma_std"] = ewma_std

    # Standardized deviation
    result["ewma_zscore"] = np.where(
        ewma_std > 0,
        (result[column] - ewma_mean) / ewma_std,
        0.0
    )

    # Flag anomalies
    result["ewma_anomaly"] = (result["ewma_zscore"].abs() > threshold).astype(int)

    # Direction
    result["ewma_direction"] = np.where(
        result["ewma_anomaly"] == 1,
        np.sign(result["ewma_zscore"]),
        0
    )

    n_anomalies = result["ewma_anomaly"].sum()
    pct = n_anomalies / len(result) * 100
    logger.info(
        f"EWMA detector: {n_anomalies} anomalies detected "
        f"({pct:.2f}%) with alpha={alpha}, threshold={threshold}"
    )

    return result


def get_anomaly_dates_ewma(df: pd.DataFrame) -> pd.DatetimeIndex:
    """
    Returns dates where EWMA anomalies were detected

    Args:
        df: DataFrame with ewma_anomaly column

    Returns:
        DatetimeIndex of anomaly dates
    """
    if "ewma_anomaly" not in df.columns:
        logger.warning("No ewma_anomaly column found")
        return pd.DatetimeIndex([])

    return df[df["ewma_anomaly"] == 1].index


if __name__ == "__main__":
    from src.preprocessing import preprocess_all
    from src.config import ASSETS

    data = preprocess_all(ASSETS)

    for ticker, df in data.items():
        print(f"\n=== {ticker} ===")
        result = detect_anomalies_ewma(df)
        anomaly_dates = get_anomaly_dates_ewma(result)

        print(f"Total records: {len(result)}")
        print(f"Anomalies detected: {len(anomaly_dates)}")
        print(f"Anomaly rate: {len(anomaly_dates)/len(result)*100:.2f}%")

        if len(anomaly_dates) > 0:
            print("First 5 anomaly dates:")
            for date in anomaly_dates[:5]:
                score = result.loc[date, "ewma_zscore"]
                ret = result.loc[date, "returns"]
                print(f"  {date.date()} | EWMA Z: {score:.2f} | Return: {ret:.4f}")