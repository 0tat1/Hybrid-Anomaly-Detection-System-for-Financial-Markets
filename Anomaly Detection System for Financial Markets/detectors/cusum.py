"""
CUSUM (Cumulative Sum) anomaly detector for detecting structural shifts in financial time series
"""

import pandas as pd
import numpy as np
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Default parameters
CUSUM_THRESHOLD = 0.1   # h: decision threshold
CUSUM_DRIFT = 0.2     # k: allowable slack / drift parameter


def detect_anomalies_cusum(
    df: pd.DataFrame,
    column: str = "returns",
    threshold: float = CUSUM_THRESHOLD,
    drift: float = CUSUM_DRIFT
) -> pd.DataFrame:
    """
    Detects structural shifts using two-sided CUSUM scheme

    C+_t = max(0, C+_{t-1} + y_t - mu0 - k)
    C-_t = max(0, C-_{t-1} - y_t + mu0 - k)

    Anomaly when C+_t > h or C-_t > h

    Args:
        df: Preprocessed DataFrame with financial features
        column: Column to apply CUSUM detection on
        threshold: Decision threshold h
        drift: Allowable drift k

    Returns:
        DataFrame with CUSUM signals added
    """
    if column not in df.columns:
        logger.error(f"Column '{column}' not found in DataFrame")
        return df

    result = df.copy()
    series = result[column].fillna(0).values

    mu0 = np.mean(series[:60])
    sigma = np.std(series[:60])
    k = drift * sigma

    n = len(series)
    c_plus = np.zeros(n)
    c_minus = np.zeros(n)
    cusum_anomaly = np.zeros(n, dtype=int)

    for t in range(1, n):
        c_plus[t] = max(0, c_plus[t-1] + series[t] - mu0 - k)
        c_minus[t] = max(0, c_minus[t-1] - series[t] + mu0 - k)

        if c_plus[t] > threshold or c_minus[t] > threshold:
            cusum_anomaly[t] = 1
            c_plus[t] = 0
            c_minus[t] = 0

    result["cusum_plus"] = c_plus
    result["cusum_minus"] = c_minus
    result["cusum_anomaly"] = cusum_anomaly

    n_anomalies = cusum_anomaly.sum()
    pct = n_anomalies / n * 100
    logger.info(
        f"CUSUM detector: {n_anomalies} structural shifts detected "
        f"({pct:.2f}%) with threshold={threshold}, drift={drift}"
    )

    return result



def get_anomaly_dates_cusum(df: pd.DataFrame) -> pd.DatetimeIndex:
    """Returns dates of CUSUM anomalies"""
    if "cusum_anomaly" not in df.columns:
        return pd.DatetimeIndex([])
    return df[df["cusum_anomaly"] == 1].index



if __name__ == "__main__":
    from src.preprocessing import preprocess_all
    from src.config import ASSETS

    data = preprocess_all(ASSETS)

    for ticker, df in data.items():
        print(f"\n{'='*50}")
        print(f"TICKER: {ticker}")
        print(f"{'='*50}")

        cusum_result = detect_anomalies_cusum(df)
        cusum_dates = get_anomaly_dates_cusum(cusum_result)

        print(f"CUSUM anomalies: {len(cusum_dates)}")

        if len(cusum_dates) > 0:
            print("CUSUM top dates:")
            for date in cusum_dates[:5]:
                ret = df.loc[date, "returns"] if date in df.index else None
                if ret is not None:
                    print(f"  {date.date()} | Return: {ret:.4f}")

