"""
Evaluation module - calculates quality metrics for anomaly detection and forecasting
"""

import pandas as pd
import numpy as np
import logging
from typing import Dict, List

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# ============================================================
# GOLD-STANDARD GROUND TRUTH
# Independently verified major market events per asset.
# Used to evaluate detectors without circular consensus dependency.
# ============================================================

GOLD_STANDARD_ANOMALIES: Dict[str, List[str]] = {
    "BZ=F": [
        "2020-03-09",  # COVID crash + Saudi-Russia price war (-25%)
        "2020-04-20",  # WTI negative prices panic
        "2021-11-26",  # Omicron variant discovery (-11%)
        "2022-02-24",  # Russia invades Ukraine (+8%)
        "2022-03-07",  # EU oil embargo talks — Brent peaks at $139
        "2022-03-09",  # Peace talks rumor — sharp reversal (-13%)
        "2022-08-01",  # Recession fears + strong USD
        "2025-04-03",  # OPEC+ triple output increase + Trump tariffs
    ],
    "HO=F": [
        "2020-03-09",
        "2021-11-26",
        "2022-02-24",
        "2022-03-07",
        "2022-03-09",
        "2025-04-03",
    ],
    "RB=F": [
        "2020-03-09",
        "2021-11-26",
        "2022-02-24",
        "2022-03-07",
        "2022-03-09",
        "2025-04-03",
    ],
    "NG=F": [
        "2020-03-09",
        "2021-11-26",
        "2022-02-24",
    ],
    "UAH=X": [
        "2022-02-24",
        "2022-03-01",
        "2022-03-09",
    ],
}


def evaluate_vs_gold_standard(
    result_df: pd.DataFrame,
    ticker: str,
    tolerance_days: int = 1,
) -> pd.DataFrame:
    """
    Evaluates each detector against independently verified market event dates.
    Avoids the circular problem of using consensus as ground truth.

    A detector 'catches' an event if it fires within ±tolerance_days of the event date.

    Returns a DataFrame with per-detector recall against gold standard.
    """
    gold_dates = GOLD_STANDARD_ANOMALIES.get(ticker, [])
    if not gold_dates:
        logger.warning(f"No gold standard dates defined for {ticker}")
        return pd.DataFrame()

    gold_ts = pd.to_datetime(gold_dates)
    idx = result_df.index.tz_localize(None) if result_df.index.tz is not None else result_df.index

    detector_cols = {
        "Z-score":         "zscore_anomaly",
        "EWMA":            "ewma_anomaly",
        "Isolation Forest":"if_anomaly",
        "CUSUM":           "cusum_anomaly",
        "Consensus":       "consensus_anomaly",
    }

    rows = []
    for event_date in gold_ts:
        window = pd.date_range(
            event_date - pd.Timedelta(days=tolerance_days),
            event_date + pd.Timedelta(days=tolerance_days),
        )
        window_in_data = idx[idx.isin(window)]
        row = {"event_date": str(event_date)[:10]}
        for name, col in detector_cols.items():
            if col in result_df.columns and len(window_in_data) > 0:
                row[name] = int(result_df.iloc[idx.get_indexer(window_in_data)][col].max())
            else:
                row[name] = None
        rows.append(row)

    detail_df = pd.DataFrame(rows).set_index("event_date")

    # Summary: recall per detector = events caught / total events
    summary_rows = []
    for name in detector_cols:
        if name not in detail_df.columns:
            continue
        col_data = detail_df[name].dropna()
        caught = int(col_data.sum())
        total  = len(col_data)
        summary_rows.append({
            "detector": name,
            "caught":   caught,
            "total":    total,
            "recall_gs": round(caught / total, 3) if total > 0 else 0.0,
        })

    summary_df = pd.DataFrame(summary_rows)
    logger.info(
        f"Gold-standard evaluation [{ticker}] — "
        + ", ".join(
            f"{r['detector']}: {r['caught']}/{r['total']}"
            for _, r in summary_df.iterrows()
        )
    )
    return summary_df


# ============================================================
# ANOMALY DETECTION METRICS
# ============================================================

def precision_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Precision = TP / (TP + FP)
    """
    tp = np.sum((y_true == 1) & (y_pred == 1))
    fp = np.sum((y_true == 0) & (y_pred == 1))
    return tp / (tp + fp) if (tp + fp) > 0 else 0.0


def recall_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Recall = TP / (TP + FN)
    """
    tp = np.sum((y_true == 1) & (y_pred == 1))
    fn = np.sum((y_true == 1) & (y_pred == 0))
    return tp / (tp + fn) if (tp + fn) > 0 else 0.0


def f1_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    F1 = 2 * Precision * Recall / (Precision + Recall)
    """
    p = precision_score(y_true, y_pred)
    r = recall_score(y_true, y_pred)
    return 2 * p * r / (p + r) if (p + r) > 0 else 0.0


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """
    Computes confusion matrix components
    """
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    return {"TP": tp, "FP": fp, "FN": fn, "TN": tn}


def evaluate_detector(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    detector_name: str = ""
) -> dict:
    """
    Full evaluation of a single anomaly detector

    Args:
        y_true: Ground truth labels (0/1)
        y_pred: Predicted labels (0/1)
        detector_name: Name for logging

    Returns:
        Dict with all metrics
    """
    cm = confusion_matrix(y_true, y_pred)
    p = precision_score(y_true, y_pred)
    r = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)

    # False Positive Rate
    fpr = cm["FP"] / (cm["FP"] + cm["TN"]) if (cm["FP"] + cm["TN"]) > 0 else 0.0

    metrics = {
        "detector": detector_name,
        "precision": round(p, 4),
        "recall": round(r, 4),
        "f1_score": round(f1, 4),
        "fpr": round(fpr, 4),
        **cm
    }

    logger.info(
        f"{detector_name}: Precision={p:.4f}, Recall={r:.4f}, "
        f"F1={f1:.4f}, FPR={fpr:.4f} | "
        f"TP={cm['TP']}, FP={cm['FP']}, FN={cm['FN']}, TN={cm['TN']}"
    )

    return metrics


def compare_detectors(
    df: pd.DataFrame,
    ground_truth_col: str = "consensus_anomaly"
) -> pd.DataFrame:
    """
    Compares all detectors against consensus ground truth

    Args:
        df: DataFrame with all detector signals
        ground_truth_col: Column to use as ground truth

    Returns:
        DataFrame with comparison metrics
    """
    if ground_truth_col not in df.columns:
        logger.error(f"Ground truth column '{ground_truth_col}' not found")
        return pd.DataFrame()

    y_true = df[ground_truth_col].fillna(0).astype(int).values

    detector_cols = {
        "Z-score": "zscore_anomaly",
        "EWMA": "ewma_anomaly",
        "Isolation Forest": "if_anomaly",
        "CUSUM": "cusum_anomaly"
    }

    results = []
    for name, col in detector_cols.items():
        if col in df.columns:
            y_pred = df[col].fillna(0).astype(int).values
            metrics = evaluate_detector(y_true, y_pred, detector_name=name)
            results.append(metrics)

    return pd.DataFrame(results)


# ============================================================
# FORECASTING METRICS
# ============================================================

def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean Absolute Error"""
    return float(np.mean(np.abs(y_true - y_pred)))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Root Mean Squared Error"""
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean Absolute Percentage Error"""
    mask = y_true != 0
    if mask.sum() == 0:
        return float("nan")
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)


def directional_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Directional Accuracy - fraction of correct direction predictions
    DA = mean(sign(y_t - y_{t-1}) == sign(y_hat_t - y_{t-1}))
    """
    if len(y_true) < 2:
        return float("nan")

    true_dir = np.sign(np.diff(y_true))
    pred_dir = np.sign(y_pred[1:] - y_true[:-1])
    return float(np.mean(true_dir == pred_dir))


def evaluate_forecast(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    ticker: str = ""
) -> dict:
    """
    Full evaluation of ARIMA forecasting quality

    Args:
        y_true: Actual values
        y_pred: Predicted values
        ticker: Asset ticker for logging

    Returns:
        Dict with forecasting metrics
    """
    # Align lengths
    min_len = min(len(y_true), len(y_pred))
    y_true = y_true[:min_len]
    y_pred = y_pred[:min_len]

    metrics = {
        "ticker": ticker,
        "mae": round(mae(y_true, y_pred), 6),
        "rmse": round(rmse(y_true, y_pred), 6),
        "mape": round(mape(y_true, y_pred), 4),
        "directional_accuracy": round(directional_accuracy(y_true, y_pred), 4),
        "n_obs": min_len
    }

    logger.info(
        f"Forecast metrics {ticker}: "
        f"MAE={metrics['mae']:.6f}, RMSE={metrics['rmse']:.6f}, "
        f"MAPE={metrics['mape']:.2f}%, DA={metrics['directional_accuracy']:.4f}"
    )

    return metrics


def evaluate_arima_residuals(
    df: pd.DataFrame,
    ticker: str = ""
) -> dict:
    """
    Evaluates ARIMA model quality via residual analysis

    Args:
        df: DataFrame with arima_residual column
        ticker: Asset ticker

    Returns:
        Dict with residual statistics
    """
    if "arima_residual" not in df.columns:
        logger.warning("No arima_residual column found")
        return {}

    residuals = df["arima_residual"].dropna()

    metrics = {
        "ticker": ticker,
        "residual_mean": round(float(residuals.mean()), 6),
        "residual_std": round(float(residuals.std()), 6),
        "residual_skew": round(float(residuals.skew()), 4),
        "residual_kurt": round(float(residuals.kurt()), 4),
        "large_residuals": int(
            (residuals.abs() > 3 * residuals.std()).sum()
        )
    }

    logger.info(
        f"Residuals {ticker}: mean={metrics['residual_mean']:.6f}, "
        f"std={metrics['residual_std']:.6f}, "
        f"large={metrics['large_residuals']}"
    )

    return metrics


# ============================================================
# BASELINE, MCNEMAR TEST, ROC/AUC
# ============================================================

def compute_baseline_metrics(
    result_df: pd.DataFrame,
    anomalies: pd.DataFrame,
    ticker: str = "",
    z_threshold: float = 2.0,
) -> dict:
    """
    Naive static baseline: flags any day where |return| > z_threshold * global_std.
    Used to show that our weighted consensus outperforms a simple rule.
    """
    returns = result_df["returns"].dropna()
    global_std = returns.std()
    threshold = z_threshold * global_std

    baseline_dates = returns.index[returns.abs() > threshold]
    consensus_dates = anomalies.index if not anomalies.empty else pd.DatetimeIndex([])

    overlap = set(baseline_dates).intersection(set(consensus_dates))
    n_baseline  = len(baseline_dates)
    n_consensus = len(consensus_dates)
    n_overlap   = len(overlap)

    precision = n_overlap / n_baseline if n_baseline > 0 else 0.0
    recall    = n_overlap / n_consensus if n_consensus > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    logger.info(
        f"Baseline [{ticker}] (|ret|>{z_threshold}σ): "
        f"fires={n_baseline}, prec={precision:.3f}, rec={recall:.3f}, F1={f1:.3f}"
    )
    return {
        "baseline_fires":     n_baseline,
        "baseline_precision": round(precision, 4),
        "baseline_recall":    round(recall, 4),
        "baseline_f1":        round(f1, 4),
        "consensus_fires":    n_consensus,
        "sigma_threshold":    round(float(threshold), 6),
        "z_threshold":        z_threshold,
    }


def mcnemar_test_detectors(
    result_df: pd.DataFrame,
    ticker: str = "",
    tolerance_days: int = 1,
) -> pd.DataFrame:
    """
    Pairwise McNemar's test between all detector pairs on gold-standard events.
    Tests whether two detectors differ significantly in which events they catch.
    Returns DataFrame with chi2, p-value, and significance flag per pair.
    """
    try:
        from scipy.stats import chi2 as _chi2
    except ImportError:
        logger.error("scipy not installed — McNemar test unavailable")
        return pd.DataFrame()

    gold_dates = GOLD_STANDARD_ANOMALIES.get(ticker, [])
    if not gold_dates:
        return pd.DataFrame()

    gold_ts = pd.to_datetime(gold_dates)
    idx = result_df.index.tz_localize(None) if result_df.index.tz is not None else result_df.index

    detector_cols = {
        "Z-score":          "zscore_anomaly",
        "EWMA":             "ewma_anomaly",
        "Isolation Forest": "if_anomaly",
        "CUSUM":            "cusum_anomaly",
    }

    # For each gold event, record whether each detector caught it
    catches: Dict[str, np.ndarray] = {}
    for name, col in detector_cols.items():
        if col not in result_df.columns:
            continue
        caught = []
        for event_date in gold_ts:
            window = pd.date_range(
                event_date - pd.Timedelta(days=tolerance_days),
                event_date + pd.Timedelta(days=tolerance_days),
            )
            window_in = idx[idx.isin(window)]
            if len(window_in) > 0:
                fired = int(result_df.iloc[idx.get_indexer(window_in)][col].max())
            else:
                fired = 0
            caught.append(fired)
        catches[name] = np.array(caught)

    names = list(catches.keys())
    rows = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a_name, b_name = names[i], names[j]
            a, b = catches[a_name], catches[b_name]

            only_a  = int(np.sum((a == 1) & (b == 0)))
            only_b  = int(np.sum((a == 0) & (b == 1)))
            both    = int(np.sum((a == 1) & (b == 1)))
            neither = int(np.sum((a == 0) & (b == 0)))

            n_discordant = only_a + only_b
            if n_discordant == 0:
                chi2_stat, p_val = 0.0, 1.0
            else:
                chi2_stat = (abs(only_a - only_b) - 1) ** 2 / n_discordant
                p_val = float(1 - _chi2.cdf(chi2_stat, df=1))

            rows.append({
                "Детектор A":   a_name,
                "Детектор B":   b_name,
                "Тільки A":     only_a,
                "Тільки B":     only_b,
                "Обидва":       both,
                "Жоден":        neither,
                "χ²":           round(chi2_stat, 3),
                "p-value":      round(p_val, 4),
                "Значущий":     "✅ p<0.05" if p_val < 0.05 else "—",
            })

    df_out = pd.DataFrame(rows)
    logger.info(f"McNemar [{ticker}]: {len(rows)} пар перевірено")
    return df_out


def compute_roc_curves(
    result_df: pd.DataFrame,
    ticker: str = "",
    tolerance_days: int = 1,
) -> dict:
    """
    ROC data for each detector vs gold-standard events.
    Binary detectors → single (FPR, TPR) point.
    weighted_score   → full ROC curve by varying threshold.
    """
    try:
        from sklearn.metrics import roc_curve, auc as _auc
    except ImportError:
        logger.error("sklearn not installed — ROC unavailable")
        return {}

    gold_dates = GOLD_STANDARD_ANOMALIES.get(ticker, [])
    if not gold_dates:
        return {}

    gold_ts = pd.to_datetime(gold_dates)
    idx = result_df.index.tz_localize(None) if result_df.index.tz is not None else result_df.index

    # y_true: 1 if trading day is within tolerance of a gold event
    y_true = np.zeros(len(idx))
    for event_date in gold_ts:
        for i, d in enumerate(idx):
            if abs((d - event_date).days) <= tolerance_days:
                y_true[i] = 1

    if y_true.sum() == 0:
        return {}

    detector_cols = {
        "Z-score":          "zscore_anomaly",
        "EWMA":             "ewma_anomaly",
        "Isolation Forest": "if_anomaly",
        "CUSUM":            "cusum_anomaly",
    }

    roc_data: dict = {}

    for name, col in detector_cols.items():
        if col not in result_df.columns:
            continue
        y_pred = result_df[col].fillna(0).astype(float).values
        tp = float(np.sum((y_true == 1) & (y_pred == 1)))
        fp = float(np.sum((y_true == 0) & (y_pred == 1)))
        fn = float(np.sum((y_true == 1) & (y_pred == 0)))
        tn = float(np.sum((y_true == 0) & (y_pred == 0)))
        tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        roc_data[name] = {
            "is_curve":  False,
            "point_fpr": round(fpr, 4),
            "point_tpr": round(tpr, 4),
            "auc":       round((tpr + (1 - fpr)) / 2, 3),
        }

    if "weighted_score" in result_df.columns:
        scores = result_df["weighted_score"].fillna(0).values
        try:
            fpr_arr, tpr_arr, _ = roc_curve(y_true, scores)
            auc_val = float(_auc(fpr_arr, tpr_arr))
            roc_data["Консенсус"] = {
                "is_curve": True,
                "fpr":      fpr_arr.tolist(),
                "tpr":      tpr_arr.tolist(),
                "auc":      round(auc_val, 3),
            }
        except Exception as e:
            logger.warning(f"ROC curve failed: {e}")

    logger.info(
        f"ROC [{ticker}]: "
        + ", ".join(f"{n} AUC={d['auc']}" for n, d in roc_data.items())
    )
    return roc_data


if __name__ == "__main__":
    from src.preprocessing import preprocess_all
    from src.config import ASSETS
    from fusion import run_fusion_pipeline
    from models.arima import run_arima_pipeline

    data = preprocess_all(ASSETS)

    print("\n" + "="*60)
    print("ANOMALY DETECTION EVALUATION")
    print("="*60)

    for ticker, df in data.items():
        print(f"\n--- {ticker} ---")

        # Run fusion pipeline
        result, anomalies = run_fusion_pipeline(df)

        # Compare individual detectors vs consensus
        comparison = compare_detectors(result)
        if not comparison.empty:
            print(comparison[["detector", "precision", "recall",
                               "f1_score", "TP", "FP"]].to_string(index=False))

    print("\n" + "="*60)
    print("ARIMA FORECASTING EVALUATION")
    print("="*60)

    for ticker, df in data.items():
        print(f"\n--- {ticker} ---")

        result, forecast, summary = run_arima_pipeline(df, ticker=ticker)

        # Evaluate residuals
        res_metrics = evaluate_arima_residuals(result, ticker=ticker)
        if res_metrics:
            print(f"  Residual mean:  {res_metrics['residual_mean']:.6f}")
            print(f"  Residual std:   {res_metrics['residual_std']:.6f}")
            print(f"  Large residuals:{res_metrics['large_residuals']}")

        # In-sample forecast evaluation
        if "arima_residual" in result.columns:
            actual = result["log_returns"].dropna().values
            predicted = actual - result["arima_residual"].dropna().values
            fm = evaluate_forecast(actual, predicted, ticker=ticker)
            print(f"  MAE:  {fm['mae']:.6f}")
            print(f"  RMSE: {fm['rmse']:.6f}")
            print(f"  DA:   {fm['directional_accuracy']:.4f}")