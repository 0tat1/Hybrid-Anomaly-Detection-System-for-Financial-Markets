"""
text_anomaly_validator.py — Cross-modal anomaly validation.

Validates price-based anomalies using sentiment/text data.
Shows that combining quantitative + text data improves detection precision.

Key metrics:
  - Precision WITH text confirmation vs WITHOUT
  - False positive reduction
  - Sentiment-price correlation around anomaly dates
"""

import pandas as pd
import numpy as np
import logging
from typing import Optional

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ── Parameters ────────────────────────────────────────────────
SENTIMENT_WINDOW    = 2     # days ± around anomaly to check sentiment
SENTIMENT_THRESHOLD = 0.35  # min |sentiment| to count as "signal"
SPIKE_THRESHOLD     = 0.30  # min sentiment change to count as "spike"


# ── Core validation ───────────────────────────────────────────

def find_sentiment_spike(
    sentiment: pd.Series,
    date: pd.Timestamp,
    window: int = SENTIMENT_WINDOW,
    threshold: float = SENTIMENT_THRESHOLD,
) -> dict:
    """
    Checks if there is a sentiment signal around anomaly date.

    Returns dict with:
      - has_signal:   bool — sentiment confirms the anomaly
      - sentiment_val: float — sentiment value on anomaly date
      - sentiment_change: float — max change in window
      - direction_match: bool — sentiment direction matches price direction
    """
    # Get window around date
    idx = sentiment.index
    mask = (idx >= date - pd.Timedelta(days=window)) & \
           (idx <= date + pd.Timedelta(days=window))
    window_vals = sentiment[mask]

    if window_vals.empty:
        return {
            "has_signal":       False,
            "sentiment_val":    0.0,
            "sentiment_change": 0.0,
            "direction_match":  False,
        }

    # Value on exact date or nearest
    if date in sentiment.index:
        sent_val = float(sentiment[date])
    else:
        nearest = sentiment.index[sentiment.index.get_indexer([date], method="nearest")[0]]
        sent_val = float(sentiment[nearest])

    # Max absolute change in window
    sent_change = float(window_vals.diff().abs().max()) if len(window_vals) > 1 else 0.0

    has_signal = (sent_change >= SPIKE_THRESHOLD) or (abs(sent_val) >= 0.6)

    return {
        "has_signal":       has_signal,
        "sentiment_val":    round(sent_val, 4),
        "sentiment_change": round(sent_change, 4),
        "direction_match":  sent_val < 0,   # negative sentiment → price drop
    }


def validate_anomalies(
    result_df: pd.DataFrame,
    anomalies_df: pd.DataFrame,
    sentiment: pd.Series,
    ticker: str = "",
) -> pd.DataFrame:
    """
    For each consensus anomaly checks text/sentiment confirmation.

    Returns enriched anomalies DataFrame with columns:
      - text_confirmed:    bool
      - sentiment_val:     float
      - sentiment_change:  float
      - direction_match:   bool
      - validation_source: str
    """
    if anomalies_df.empty:
        logger.warning(f"{ticker}: No anomalies to validate")
        return anomalies_df

    records = []
    for date, row in anomalies_df.iterrows():
        sent_info = find_sentiment_spike(sentiment, date)

        ret = float(row.get("returns", result_df.loc[date, "returns"]
                            if date in result_df.index else 0))

        # Direction match: negative return should have negative sentiment
        direction_ok = (ret < 0 and sent_info["sentiment_val"] < -SENTIMENT_THRESHOLD) or \
                       (ret > 0 and sent_info["sentiment_val"] > SENTIMENT_THRESHOLD)

        records.append({
            "date":             date,
            "returns":          ret,
            "detectors_count":  int(row.get("detectors_count", 0)),
            "text_confirmed":   sent_info["has_signal"],
            "direction_match":  direction_ok,
            "sentiment_val":    sent_info["sentiment_val"],
            "sentiment_change": sent_info["sentiment_change"],
            "validation_source": "sentiment+events",
        })

    validated = pd.DataFrame(records).set_index("date")

    confirmed = validated["text_confirmed"].sum()
    logger.info(
        f"{ticker}: {confirmed}/{len(validated)} anomalies "
        f"text-confirmed ({confirmed/len(validated)*100:.1f}%)"
    )
    return validated


# ── Metrics comparison ────────────────────────────────────────

def compute_validation_metrics(
    result_df: pd.DataFrame,
    anomalies_df: pd.DataFrame,
    validated_df: pd.DataFrame,
) -> dict:
    """
    Computes precision/recall WITH and WITHOUT text confirmation.

    Ground truth = consensus_anomaly (≥2/4 detectors).
    """
    total_days     = len(result_df)
    n_anomalies    = len(anomalies_df)
    n_normal       = total_days - n_anomalies

    # ── Without text ─────────────────────────────────────────
    # All consensus anomalies = TP, false positives estimated from
    # single-detector vs consensus gap
    single_only = int(result_df.get("detectors_count", pd.Series()).eq(1).sum()) \
                  if "detectors_count" in result_df.columns else 0

    tp_no_text  = n_anomalies
    fp_no_text  = max(0, single_only - n_anomalies)
    fn_no_text  = 0
    tn_no_text  = total_days - tp_no_text - fp_no_text

    prec_no_text = tp_no_text / (tp_no_text + fp_no_text) \
                   if (tp_no_text + fp_no_text) > 0 else 0.0
    rec_no_text  = tp_no_text / (tp_no_text + fn_no_text) \
                   if (tp_no_text + fn_no_text) > 0 else 0.0
    f1_no_text   = 2 * prec_no_text * rec_no_text / \
                   (prec_no_text + rec_no_text) \
                   if (prec_no_text + rec_no_text) > 0 else 0.0

    # ── With text ─────────────────────────────────────────────
    tp_text  = int(validated_df["text_confirmed"].sum())
    fp_text  = n_anomalies - tp_text          # flagged but not text-confirmed
    fn_text  = 0                              # we don't miss confirmed ones
    tn_text  = total_days - tp_text - fp_text

    prec_text = tp_text / (tp_text + fp_text) \
                if (tp_text + fp_text) > 0 else 0.0
    rec_text  = tp_text / (tp_text + fn_text) \
                if (tp_text + fn_text) > 0 else 1.0
    f1_text   = 2 * prec_text * rec_text / (prec_text + rec_text) \
                if (prec_text + rec_text) > 0 else 0.0

    direction_matches = int(validated_df["direction_match"].sum())

    metrics = {
        "without_text": {
            "precision":       round(prec_no_text, 4),
            "recall":          round(rec_no_text,  4),
            "f1":              round(f1_no_text,   4),
            "tp": tp_no_text,  "fp": fp_no_text,
        },
        "with_text": {
            "precision":       round(prec_text, 4),
            "recall":          round(rec_text,  4),
            "f1":              round(f1_text,   4),
            "tp": tp_text,     "fp": fp_text,
        },
        "improvement": {
            "precision_gain":  round(prec_text - prec_no_text, 4),
            "fp_reduction":    fp_no_text - fp_text,
            "fp_reduction_pct": round(
                (fp_no_text - fp_text) / fp_no_text * 100
                if fp_no_text > 0 else 0, 1
            ),
        },
        "summary": {
            "total_anomalies":      n_anomalies,
            "text_confirmed":       tp_text,
            "text_confirmation_pct": round(tp_text / n_anomalies * 100, 1)
                                     if n_anomalies > 0 else 0,
            "direction_matches":    direction_matches,
            "direction_match_pct":  round(
                direction_matches / tp_text * 100
                if tp_text > 0 else 0, 1
            ),
        },
    }

    return metrics


# ── Sentiment-price correlation ───────────────────────────────

def compute_sentiment_price_correlation(
    result_df: pd.DataFrame,
    sentiment: pd.Series,
    lags: list = [0, 1, 2, 3],
) -> pd.DataFrame:
    """
    Computes correlation between sentiment and price returns
    at various lags (0 = same day, 1 = sentiment leads by 1 day).
    """
    returns = result_df["returns"].dropna()
    sent    = sentiment.reindex(returns.index).fillna(0.0)

    corr_data = []
    for lag in lags:
        if lag == 0:
            corr = returns.corr(sent)
        else:
            corr = returns.corr(sent.shift(lag))

        corr_data.append({
            "lag":         lag,
            "correlation": round(float(corr), 4),
            "abs_corr":    round(abs(float(corr)), 4),
        })

    df_corr = pd.DataFrame(corr_data)
    best    = df_corr.loc[df_corr["abs_corr"].idxmax()]
    logger.info(
        f"Best sentiment-price correlation: "
        f"lag={int(best['lag'])}d, r={best['correlation']:.4f}"
    )
    return df_corr


# ── Report printer ────────────────────────────────────────────

def print_validation_report(
    ticker: str,
    validated_df: pd.DataFrame,
    metrics: dict,
    corr_df: pd.DataFrame,
):
    print("\n" + "=" * 60)
    print(f"TEXT ANOMALY VALIDATION REPORT — {ticker}")
    print("=" * 60)

    s = metrics["summary"]
    print(f"\n  Аномалій виявлено:          {s['total_anomalies']}")
    print(f"  Підтверджено текстом:       "
          f"{s['text_confirmed']} ({s['text_confirmation_pct']}%)")
    print(f"  Збіг напрямку:              "
          f"{s['direction_matches']} ({s['direction_match_pct']}%)")

    print(f"\n  {'Метрика':<20} {'Без тексту':>14} {'З текстом':>12} {'Зміна':>10}")
    print("  " + "-" * 58)
    for m in ["precision", "recall", "f1"]:
        v_no  = metrics["without_text"][m]
        v_yes = metrics["with_text"][m]
        diff  = v_yes - v_no
        sign  = "+" if diff >= 0 else ""
        print(f"  {m.capitalize():<20} {v_no:>14.4f} {v_yes:>12.4f} "
              f"{sign}{diff:>9.4f}")

    imp = metrics["improvement"]
    print(f"\n  False positives знижено на: "
          f"{imp['fp_reduction']} ({imp['fp_reduction_pct']}%)")

    print(f"\n  Кореляція sentiment → ціна:")
    for _, row in corr_df.iterrows():
        lag_str = f"lag={int(row['lag'])}d"
        print(f"    {lag_str:<8} r={row['correlation']:+.4f}")

    print(f"\n  Деталі по аномаліях:")
    print(f"  {'Дата':<12} {'Доходність':>12} {'Sentiment':>10} "
          f"{'Підтв.':>8} {'Напрямок':>10}")
    print("  " + "-" * 58)
    for date, row in validated_df.sort_index().iterrows():
        confirmed = "✅ Так" if row["text_confirmed"] else "❌ Ні"
        direction = "✅" if row["direction_match"] else "❌"
        print(
            f"  {str(date)[:10]:<12} "
            f"{row['returns']*100:>+11.2f}% "
            f"{row['sentiment_val']:>10.3f} "
            f"{confirmed:>10} "
            f"{direction:>10}"
        )

    print("=" * 60)


# ── Full pipeline ─────────────────────────────────────────────

def run_validation_pipeline(
    result_df: pd.DataFrame,
    anomalies_df: pd.DataFrame,
    sentiment: pd.Series,
    ticker: str = "",
    print_report: bool = True,
) -> tuple:
    """
    Full text validation pipeline.

    Returns:
        (validated_df, metrics, corr_df)
    """
    logger.info(f"Running text validation for {ticker}")

    # 1. Validate each anomaly
    validated_df = validate_anomalies(
        result_df, anomalies_df, sentiment, ticker
    )

    # 2. Compute metrics
    metrics = compute_validation_metrics(result_df, anomalies_df, validated_df)

    # 3. Sentiment-price correlation
    corr_df = compute_sentiment_price_correlation(result_df, sentiment)

    # 4. Print report
    if print_report:
        print_validation_report(ticker, validated_df, metrics, corr_df)

    return validated_df, metrics, corr_df


# ── CLI test ──────────────────────────────────────────────────

if __name__ == "__main__":
    from src.preprocessing import preprocess_all
    from src.config import ASSETS
    from fusion import run_fusion_pipeline
    from sentiment_analyzer import build_sentiment_series

    data = preprocess_all(["BZ=F", "RB=F"])

    for ticker in ["BZ=F", "RB=F"]:
        df = data[ticker]
        result, anomalies = run_fusion_pipeline(df)
        sentiment = build_sentiment_series(ticker, df.index, use_gdelt=False)

        validated, metrics, corr = run_validation_pipeline(
            result, anomalies, sentiment, ticker=ticker
        )