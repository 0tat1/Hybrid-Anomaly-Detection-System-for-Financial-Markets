"""
sentiment_analyzer.py — Daily sentiment scores for ARIMAX exogenous variable.

Strategy (waterfall):
  1. GDELT real news fetch → TextBlob sentiment
  2. Known events dict (hardcoded) → deterministic score
  3. Zero fallback (neutral)

Output: pd.Series indexed by date, values in [-1, +1]
"""

import pandas as pd
import numpy as np
import requests
import logging
from datetime import timedelta

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ── Known macro events with manual sentiment scores ───────────────────────────
# Positive = bullish for oil, Negative = bearish
KNOWN_EVENTS_SENTIMENT = {
    # Format: "YYYY-MM-DD": score
    # Strong negative (demand crash / supply surge)
    "2020-03-09": -0.95,  # Oil price war Saudi+Russia + COVID
    "2020-03-18": -0.80,  # COVID lockdowns spreading
    "2020-04-20": -0.99,  # WTI negative prices
    "2021-11-26": -0.85,  # Omicron variant panic
    "2022-08-01": -0.70,  # Recession fears + strong USD
    "2025-04-03": -0.75,  # OPEC+ surprise output increase + Trump tariffs
    "2020-09-08": -0.60,  # OPEC demand forecast cut
    "2021-03-18": -0.55,  # US inventory build + AstraZeneca pause
    "2023-10-04": -0.50,  # Hamas attack — geopolitical uncertainty
    # Strong positive (supply disruption / demand surge)
    "2022-02-24": +0.90,  # Russia invades Ukraine — supply shock
    "2022-03-01": +0.85,  # War escalation — energy prices spike
    "2022-03-07": +0.88,  # EU discusses Russia oil embargo
    "2022-03-09": +0.40,  # Mixed — peace talks rumors vs sanctions
    "2022-06-08": +0.65,  # OPEC+ modest output increase (below expectations)
    "2023-04-03": +0.70,  # OPEC+ surprise production cut
    "2024-01-15": +0.55,  # Red Sea attacks disrupt shipping
    # 2020 — COVID відновлення
"2020-05-01": +0.35,
"2020-06-05": +0.55,
"2020-07-15": +0.40,
"2020-11-09": +0.60,  # вакцина Pfizer
"2020-12-31": +0.30,

# 2021
"2021-01-05": +0.45,  # OPEC+ скорочення
"2021-03-23": -0.40,  # Suez Canal блокування
"2021-07-05": +0.50,  # OPEC+ угода
"2021-08-20": -0.35,  # Delta хвиля
"2021-10-25": +0.55,  # нафта $85

# 2022 — війна
"2022-01-17": +0.60,  # напруга Росія-Україна
"2022-02-21": +0.75,  # визнання ДНР/ЛНР
"2022-03-25": -0.30,  # мирні переговори
"2022-04-05": -0.55,  # буча — нові санкції
"2022-06-01": -0.40,  # ЄС ембарго на нафту РФ
"2022-09-26": -0.65,  # підрив Північного потоку
"2022-10-05": +0.70,  # OPEC+ різке скорочення
"2022-11-23": -0.50,  # ціновий стелі на нафту РФ

# 2023
"2023-02-24": -0.45,  # річниця вторгнення
"2023-04-03": +0.75,  # сюрприз OPEC+ скорочення
"2023-06-04": -0.35,  # OPEC+ без змін
"2023-07-31": +0.50,  # Саудівська Аравія подовжує скорочення
"2023-10-07": -0.70,  # атака ХАМАС
"2023-11-30": -0.25,  # OPEC+ відклало рішення
"2023-12-26": -0.40,  # Хуті атаки на судна

# 2024
"2024-01-12": -0.55,  # удари по Хуті
"2024-02-16": -0.30,  # переговори Газа
"2024-04-14": -0.65,  # Іран атакує Ізраїль
"2024-06-02": +0.45,  # OPEC+ продовжує скорочення
"2024-09-05": -0.50,  # слабкий попит Китай
"2024-11-05": -0.40,  # вибори США Трамп
"2024-12-05": -0.35,  # OPEC+ відклало збільшення

# 2025-26
"2025-01-20": -0.55,  # інавгурація Трампа — тарифи
"2025-02-01": -0.60,  # тарифи на Канаду/Мексику
"2025-03-04": -0.65,  # торгова війна ескалація
"2025-04-03": -0.85,  # OPEC+ різке збільшення + тарифи
"2025-04-09": +0.40,  # пауза тарифів Трампа
"2025-05-01": -0.30,  # слабкий попит
"2025-05-12": -0.45,  # торгові переговори США-Китай
"2025-06-01": -0.35,  # OPEC+ збільшення видобутку
"2025-06-13": -0.40,  # падіння попиту Європа
"2025-06-23": -0.50,  # рецесійні страхи
}

TICKER_KEYWORDS = {
    "BZ=F": ["Brent crude oil", "oil price"],
    "HO=F": ["heating oil", "diesel fuel"],
    "RB=F": ["gasoline price", "RBOB gasoline"],
}


# ── TextBlob sentiment (optional dependency) ──────────────────────────────────

def _textblob_score(text: str, ticker: str = "") -> float:
    """
    Returns sentiment score [-1, +1].
    Uses FinBERT if available, falls back to TextBlob, then 0.0.
    """
    # Try FinBERT first
    try:
        from finbert_sentiment import get_finbert_score
        return get_finbert_score(text, ticker=ticker)
    except ImportError:
        pass

    # Fallback: TextBlob
    try:
        from textblob import TextBlob
        return TextBlob(text).sentiment.polarity
    except ImportError:
        return 0.0


# ── GDELT fetch ───────────────────────────────────────────────────────────────

def _fetch_gdelt_sentiment(ticker: str, date: pd.Timestamp) -> float | None:
    """
    Fetches GDELT headlines for ticker around date and returns mean sentiment.
    Returns None if GDELT is unreachable.
    """
    keywords = TICKER_KEYWORDS.get(ticker, ["oil price"])
    query    = " OR ".join(keywords[:2])

    date_clean = date.tz_localize(None) if hasattr(date, "tzinfo") and date.tzinfo else date
    start = (date_clean - timedelta(days=1)).strftime("%Y%m%d%H%M%S")
    end   = (date_clean + timedelta(days=1)).strftime("%Y%m%d%H%M%S")

    try:
        resp = requests.get(
            "https://api.gdeltproject.org/api/v2/doc/doc",
            params={
                "query":         query,
                "mode":          "artlist",
                "maxrecords":    5,
                "startdatetime": start,
                "enddatetime":   end,
                "sort":          "relevance",
                "format":        "json",
            },
            timeout=8,
        )
        if resp.status_code != 200:
            return None

        articles = resp.json().get("articles", [])
        if not articles:
            return None

        scores = []
        for a in articles:
            text = (a.get("title", "") + " " + a.get("seendescription", "")).strip()
            if text:
                scores.append(_textblob_score(text, ticker=ticker))

        return float(np.mean(scores)) if scores else None

    except Exception:
        return None


# ── Core: score for a single date ─────────────────────────────────────────────

def get_sentiment_for_date(
    ticker: str,
    date: pd.Timestamp,
    use_gdelt: bool = True,
) -> float:
    """
    Returns sentiment score for one date using waterfall:
      1. Known events dict
      2. GDELT (if use_gdelt=True)
      3. 0.0 (neutral)
    """
    date_str = str(date)[:10]

    # 1. Known event — highest priority
    if date_str in KNOWN_EVENTS_SENTIMENT:
        score = KNOWN_EVENTS_SENTIMENT[date_str]
        logger.debug(f"Sentiment {date_str}: known event → {score:.2f}")
        return score

    # 2. GDELT
    if use_gdelt:
        gdelt_score = _fetch_gdelt_sentiment(ticker, date)
        if gdelt_score is not None:
            logger.debug(f"Sentiment {date_str}: GDELT → {gdelt_score:.2f}")
            return gdelt_score

    # 3. Neutral
    return 0.0


# ── Build full sentiment series for a date range ──────────────────────────────

def build_sentiment_series(
    ticker: str,
    dates: pd.DatetimeIndex,
    use_gdelt: bool = True,
    gdelt_sample_rate: int = 5,
) -> pd.Series:
    """
    Builds daily sentiment Series for all dates.

    For efficiency, GDELT is queried only every `gdelt_sample_rate` days
    (markets don't change sentiment daily). Between sampled days, values
    are forward-filled then smoothed.

    Args:
        ticker:            Asset ticker
        dates:             DatetimeIndex of trading days
        use_gdelt:         Whether to attempt GDELT fetch
        gdelt_sample_rate: Query GDELT every N days

    Returns:
        pd.Series indexed by dates, values in [-1, +1]
    """
    logger.info(f"Building sentiment series for {ticker}: {len(dates)} days")

    scores = {}

    for i, date in enumerate(dates):
        date_str = str(date)[:10]

        # Always check known events
        if date_str in KNOWN_EVENTS_SENTIMENT:
            scores[date] = KNOWN_EVENTS_SENTIMENT[date_str]
            continue

        # GDELT only every N days (too slow for 1500+ days)
        if use_gdelt and (i % gdelt_sample_rate == 0):
            gdelt_score = _fetch_gdelt_sentiment(ticker, date)
            if gdelt_score is not None:
                scores[date] = gdelt_score
                continue

        # Mark as NaN — will be filled below
        scores[date] = np.nan

    series = pd.Series(scores, index=dates)

    # Forward fill gaps, then fill remaining NaN with 0 (neutral)
    series = series.ffill().fillna(0.0)

    # Smooth with 5-day rolling average to avoid spiky exog variable
    series = series.rolling(window=2, min_periods=1).mean()

    # Clip to [-1, +1]
    series = series.clip(-1.0, 1.0)

    logger.info(
        f"Sentiment series built: mean={series.mean():.3f}, "
        f"std={series.std():.3f}, "
        f"non-zero={( series != 0).sum()}"
    )

    return series


# ── Quick test ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import matplotlib.pyplot as plt

    # Test on a small date range
    dates = pd.date_range("2021-10-01", "2022-06-01", freq="B")
    series = build_sentiment_series("BZ=F", dates, use_gdelt=True)

    print(f"\nSentiment series sample:")
    print(series.head(10))
    print(f"\nKnown event dates captured:")
    for d in series.index:
        if str(d)[:10] in KNOWN_EVENTS_SENTIMENT:
            print(f"  {str(d)[:10]}: {series[d]:.3f}")

    # Simple plot
    plt.figure(figsize=(14, 4))
    plt.plot(series.index, series.values, color="steelblue", linewidth=1)
    plt.axhline(0, color="gray", linestyle="--", linewidth=0.8)
    plt.fill_between(series.index, series.values, 0,
                     where=series.values > 0, alpha=0.3, color="green")
    plt.fill_between(series.index, series.values, 0,
                     where=series.values < 0, alpha=0.3, color="red")
    plt.title("Sentiment Score — BZ=F (Oct 2021 – Jun 2022)")
    plt.ylabel("Sentiment [-1, +1]")
    plt.tight_layout()
    plt.savefig("sentiment_test.png", dpi=100)
    print("\nPlot saved: sentiment_test.png")