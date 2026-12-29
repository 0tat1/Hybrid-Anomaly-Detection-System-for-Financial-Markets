"""
Fusion module - aggregates signals from all anomaly detectors
"""

import pandas as pd
import numpy as np
import logging
from src.config import MIN_DETECTORS_AGREE, DETECTOR_WEIGHTS, WEIGHTED_CONSENSUS_THRESHOLD
from detectors.zscore import detect_anomalies_zscore
from detectors.ewma import detect_anomalies_ewma
from detectors.isolation_forest import detect_anomalies_isolation_forest

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def run_all_detectors(df: pd.DataFrame) -> pd.DataFrame:
    """
    Runs all three anomaly detectors on the input DataFrame

    Args:
        df: Preprocessed DataFrame with financial features

    Returns:
        DataFrame with all detector signals added
    """
    result = df.copy()

    # Z-score detector
    zs = detect_anomalies_zscore(result)
    result["zscore"] = zs["zscore"]
    result["zscore_anomaly"] = zs["zscore_anomaly"]
    result["zscore_direction"] = zs["zscore_direction"]

    # EWMA detector
    ew = detect_anomalies_ewma(result)
    result["ewma_mean"] = ew["ewma_mean"]
    result["ewma_std"] = ew["ewma_std"]
    result["ewma_zscore"] = ew["ewma_zscore"]
    result["ewma_anomaly"] = ew["ewma_anomaly"]
    result["ewma_direction"] = ew["ewma_direction"]

    # Isolation Forest detector
    iso = detect_anomalies_isolation_forest(result)
    result["if_anomaly"] = iso["if_anomaly"]
    result["if_score"] = iso["if_score"]

    from detectors.cusum import detect_anomalies_cusum
    result = detect_anomalies_cusum(result)
    return result


def apply_consensus(
    df: pd.DataFrame,
    min_agree: int = MIN_DETECTORS_AGREE
) -> pd.DataFrame:
    """
    Applies weighted consensus: anomaly confirmed when the weighted detector
    score exceeds WEIGHTED_CONSENSUS_THRESHOLD.  Weights reflect each
    detector's historical precision — CUSUM (0.40) > Z-score/IF (0.25) > EWMA (0.10).
    raw detectors_count is kept for display purposes.
    """
    detector_cols = ["zscore_anomaly", "ewma_anomaly", "if_anomaly", "cusum_anomaly"]
    available = [c for c in detector_cols if c in df.columns]

    if len(available) == 0:
        logger.error("No detector columns found — run run_all_detectors first")
        return df

    result = df.copy()

    result["detectors_count"] = result[available].sum(axis=1)

    weighted_score = sum(
        DETECTOR_WEIGHTS.get(col, 0.25) * result[col]
        for col in available
    )
    result["weighted_score"]    = weighted_score
    result["consensus_anomaly"] = (weighted_score >= WEIGHTED_CONSENSUS_THRESHOLD).astype(int)

    max_possible = sum(DETECTOR_WEIGHTS.get(c, 0.25) for c in available)
    result["anomaly_severity"]  = weighted_score / max_possible

    n_consensus = result["consensus_anomaly"].sum()
    pct = n_consensus / len(result) * 100
    logger.info(
        f"Fusion: {n_consensus} consensus anomalies ({pct:.2f}%) "
        f"with weighted threshold={WEIGHTED_CONSENSUS_THRESHOLD} "
        f"(weights: {DETECTOR_WEIGHTS})"
    )

    return result


def get_consensus_anomalies(df: pd.DataFrame) -> pd.DataFrame:
    """
    Returns only rows where consensus anomaly was detected

    Args:
        df: DataFrame with consensus_anomaly column

    Returns:
        DataFrame with anomaly rows only
    """
    if "consensus_anomaly" not in df.columns:
        logger.warning("No consensus_anomaly column — run apply_consensus first")
        return pd.DataFrame()

    cols = ["Close", "returns", "zscore", "ewma_zscore",
        "if_score", "detectors_count", "weighted_score", "anomaly_severity"]
    if "cusum_plus" in df.columns:
        cols += ["cusum_plus", "cusum_minus"]
    anomalies = df[df["consensus_anomaly"] == 1][cols].copy()

    return anomalies


def run_fusion_pipeline(df: pd.DataFrame) -> tuple:
    """
    Full fusion pipeline: run detectors + apply consensus

    Args:
        df: Preprocessed DataFrame

    Returns:
        Tuple of (full DataFrame with all signals, anomalies DataFrame)
    """
    # Run all detectors
    result = run_all_detectors(df)

    # Apply consensus
    result = apply_consensus(result)

    # Extract anomalies
    anomalies = get_consensus_anomalies(result)

    return result, anomalies


if __name__ == "__main__":
    from src.preprocessing import preprocess_all
    from src.config import ASSETS

    data = preprocess_all(ASSETS)

    for ticker, df in data.items():
        print(f"\n{'='*50}")
        print(f"TICKER: {ticker}")
        print(f"{'='*50}")

        result, anomalies = run_fusion_pipeline(df)

        print(f"Total records:       {len(result)}")
        print(f"Consensus anomalies: {len(anomalies)}")
        print(f"Anomaly rate:        {len(anomalies)/len(result)*100:.2f}%")

        if len(anomalies) > 0:
            print(f"\nTop anomalies by severity:")
            top = anomalies.sort_values(
                "detectors_count", ascending=False
            ).head(5)

            for date, row in top.iterrows():
                print(
                    f"  {date.date()} | "
                    f"Close: {row['Close']:.2f} | "
                    f"Return: {row['returns']:.4f} | "
                    f"Detectors: {int(row['detectors_count'])}/3 | "
                    f"Z-score: {row['zscore']:.2f}"
                )