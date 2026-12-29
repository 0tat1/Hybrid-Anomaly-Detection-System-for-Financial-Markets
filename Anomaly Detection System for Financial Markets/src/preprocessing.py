"""
Module for preprocessing financial time series data
"""

import pandas as pd
import numpy as np
import logging
import os
from typing import Dict, Tuple
from src.config import (
    RAW_DATA_DIR, PROCESSED_DATA_DIR,
    VOLATILITY_WINDOW, RANDOM_SEED
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def load_raw_data(ticker: str) -> pd.DataFrame:
    """
    Loads raw CSV data for a given ticker from data/raw/

    Args:
        ticker: Asset ticker symbol (e.g. 'BZ=F')

    Returns:
        DataFrame with raw data
    """
    clean_ticker = ticker.replace("=", "_").replace("/", "_")
    filepath = os.path.join(RAW_DATA_DIR, f"{clean_ticker}_data.csv")

    if not os.path.exists(filepath):
        logger.error(f"File not found: {filepath}")
        return pd.DataFrame()

    df = pd.read_csv(filepath, index_col=0, parse_dates=True)
    df.index = pd.to_datetime(df.index, utc=True).tz_convert("America/New_York")
    logger.info(f"Loaded raw data for {ticker}: {len(df)} records")
    return df


def clean_data(df: pd.DataFrame, ticker: str) -> pd.DataFrame:
    """
    Cleans raw data: removes duplicates, handles missing values

    Args:
        df: Raw DataFrame
        ticker: Asset ticker for logging

    Returns:
        Cleaned DataFrame
    """
    initial_len = len(df)

    # Remove duplicate indices
    df = df[~df.index.duplicated(keep="first")]

    # Keep only necessary columns
    required_cols = ["Open", "High", "Low", "Close", "Volume"]
    available_cols = [c for c in required_cols if c in df.columns]
    df = df[available_cols].copy()

    # Forward fill missing values (natural for price series)
    df = df.ffill()

    # Drop remaining NaN rows
    df = df.dropna()

    # Remove rows with non-positive close prices
    df = df[df["Close"] > 0]

    logger.info(f"{ticker}: cleaned {initial_len} -> {len(df)} records")
    return df


def compute_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Computes financial features for anomaly detection

    Args:
        df: Cleaned DataFrame with OHLCV data

    Returns:
        DataFrame with added features
    """
    result = df.copy()

    # Simple and log returns
    result["returns"] = result["Close"].pct_change()
    result["log_returns"] = np.log(result["Close"] / result["Close"].shift(1))

    # Rolling volatility
    result["volatility"] = result["returns"].rolling(window=VOLATILITY_WINDOW).std()

    # Daily price range normalized by close
    result["daily_range"] = (result["High"] - result["Low"]) / result["Close"]

    # Close position within daily range
    high_low_diff = result["High"] - result["Low"]
    result["close_position"] = np.where(
        high_low_diff > 0,
        (result["Close"] - result["Low"]) / high_low_diff,
        0.5
    )

    # Volume ratio (current vs rolling average)
    if "Volume" in result.columns:
        avg_volume = result["Volume"].rolling(window=20).mean()
        result["volume_ratio"] = np.where(
            avg_volume > 0,
            result["Volume"] / avg_volume,
            1.0
        )

    # Drop NaN rows after feature computation
    result = result.dropna()

    logger.info(f"Features computed: {list(result.columns)}")
    return result


def normalize_features(df: pd.DataFrame) -> Tuple[pd.DataFrame, dict]:
    """
    Standardizes feature columns (zero mean, unit variance)

    Args:
        df: DataFrame with computed features

    Returns:
        Tuple of (normalized DataFrame, normalization params dict)
    """
    feature_cols = ["returns", "log_returns", "volatility",
                    "daily_range", "close_position"]

    if "volume_ratio" in df.columns:
        feature_cols.append("volume_ratio")

    available = [c for c in feature_cols if c in df.columns]

    norm_params = {}
    result = df.copy()

    for col in available:
        mean = df[col].mean()
        std = df[col].std()
        if std > 0:
            result[f"{col}_scaled"] = (df[col] - mean) / std
        else:
            result[f"{col}_scaled"] = 0.0
        norm_params[col] = {"mean": mean, "std": std}

    logger.info(f"Normalized features: {available}")
    return result, norm_params


def save_processed(df: pd.DataFrame, ticker: str):
    """
    Saves processed DataFrame to data/processed/

    Args:
        df: Processed DataFrame
        ticker: Asset ticker symbol
    """
    clean_ticker = ticker.replace("=", "_").replace("/", "_")
    filepath = os.path.join(PROCESSED_DATA_DIR, f"{clean_ticker}_processed.csv")
    df.to_csv(filepath)
    logger.info(f"Saved processed data for {ticker} to {filepath}")


def preprocess_all(tickers: list) -> Dict[str, pd.DataFrame]:
    """
    Full preprocessing pipeline for all tickers

    Args:
        tickers: List of ticker symbols

    Returns:
        Dict {ticker: processed DataFrame}
    """
    processed = {}

    for ticker in tickers:
        logger.info(f"--- Processing {ticker} ---")

        # Load raw data
        df = load_raw_data(ticker)
        if df.empty:
            logger.warning(f"Skipping {ticker}: no data")
            continue

        # Clean
        df = clean_data(df, ticker)
        if df.empty:
            logger.warning(f"Skipping {ticker}: empty after cleaning")
            continue

        # Compute features
        df = compute_features(df)

        # Normalize
        df, norm_params = normalize_features(df)

        # Save
        save_processed(df, ticker)

        processed[ticker] = df
        logger.info(f"Done: {ticker} -> {len(df)} records, {len(df.columns)} columns")

    logger.info(f"Preprocessing complete: {len(processed)} assets")
    return processed


if __name__ == "__main__":
    from src.config import ASSETS

    data = preprocess_all(ASSETS)

    for ticker, df in data.items():
        print(f"\n{ticker}:")
        print(f"  Records: {len(df)}")
        print(f"  Columns: {list(df.columns)}")
        print(f"  Date range: {df.index[0].date()} to {df.index[-1].date()}")
        print(f"  Avg daily return: {df['returns'].mean():.4f}")
        print(f"  Volatility (mean): {df['volatility'].mean():.4f}")