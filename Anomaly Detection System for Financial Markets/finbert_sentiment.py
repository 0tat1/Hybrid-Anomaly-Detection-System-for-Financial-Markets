"""
finbert_sentiment.py — FinBERT-based sentiment analysis for financial news.

FinBERT is a BERT model pre-trained on 4.9B financial tokens.
It understands financial context better than TextBlob.

Usage:
    from finbert_sentiment import get_finbert_score, analyze_news_sentiment
"""

import logging
import numpy as np
from typing import Optional

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ── Model loading (lazy — loads only when first called) ───────
_pipeline = None


def _load_pipeline():
    """Loads FinBERT pipeline once and caches it."""
    global _pipeline
    if _pipeline is not None:
        return _pipeline

    try:
        from transformers import pipeline
        logger.info("Loading FinBERT model (first time ~30 seconds)...")
        import os
        _FINETUNED = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "models", "finbert_energy"
        )
        _MODEL_PATH = _FINETUNED if os.path.exists(_FINETUNED) else "ProsusAI/finbert"

        _pipeline = pipeline(
            "text-classification",
            model=_MODEL_PATH,
            tokenizer=_MODEL_PATH,
            top_k=None,        # return all 3 labels with scores
            device=-1,         # CPU (no GPU needed)
            truncation=True,
            max_length=512,
        )
        logger.info("FinBERT loaded successfully!")
        return _pipeline
    except Exception as e:
        logger.error(f"FinBERT load failed: {e}")
        return None


# ── Core scoring ──────────────────────────────────────────────

def get_finbert_score(text: str, ticker: str = "") -> float:
    """
    Returns sentiment score [-1, +1] for a financial text.

    FinBERT labels: positive / negative / neutral
    Score = positive_prob - negative_prob

    Returns 0.0 if model unavailable.
    """
    # Додаємо контекст тікера
    context_map = {
        "BZ=F": "Brent crude oil price impact: ",
        "RB=F": "Gasoline fuel price impact: ",
        "NG=F": "Natural gas price impact: ",
        "UAH=X": "Ukrainian hryvnia exchange rate impact: ",
    }
    prefix = context_map.get(ticker, "")
    text_with_context = f"{prefix}{text}" if prefix else text

    if not text or len(text.strip()) < 5:
        return 0.0

    pipe = _load_pipeline()
    if pipe is None:
        return 0.0

    try:
        # Truncate to 512 tokens
        text_clean = text_with_context[:1000].strip()
        results = pipe(text_clean)[0]   # list of {label, score}

        scores = {r["label"].lower(): r["score"] for r in results}
        positive = scores.get("positive", 0.0)
        negative = scores.get("negative", 0.0)

        # Score in [-1, +1]
        score = float(positive - negative)
        return round(score, 4)

    except Exception as e:
        logger.warning(f"FinBERT scoring failed: {e}")
        return 0.0


def analyze_news_sentiment(articles: list) -> float:
    """
    Computes mean FinBERT sentiment for a list of news articles.

    Args:
        articles: List of dicts with 'title' and/or 'description'

    Returns:
        Mean sentiment score [-1, +1]
    """
    if not articles:
        return 0.0

    scores = []
    for article in articles:
        title = article.get("title", "")
        desc  = article.get("description", "")
        text  = f"{title}. {desc}".strip()

        if text and len(text) > 10:
            score = get_finbert_score(text, ticker="BZ=F")
            scores.append(score)
            logger.debug(f"FinBERT: '{title[:50]}' → {score:+.3f}")

    if not scores:
        return 0.0

    mean_score = float(np.mean(scores))
    logger.info(
        f"FinBERT analyzed {len(scores)} articles: "
        f"mean={mean_score:+.4f}"
    )
    return round(mean_score, 4)


# ── Batch scoring for efficiency ──────────────────────────────

def batch_score_texts(texts: list) -> list:
    """
    Scores multiple texts at once (faster than one-by-one).

    Returns list of scores [-1, +1].
    """
    if not texts:
        return []

    pipe = _load_pipeline()
    if pipe is None:
        return [0.0] * len(texts)

    try:
        clean_texts = [t[:1000].strip() for t in texts if t and len(t.strip()) > 5]
        if not clean_texts:
            return [0.0] * len(texts)

        results_batch = pipe(clean_texts, batch_size=8)
        scores = []
        for results in results_batch:
            label_scores = {r["label"].lower(): r["score"] for r in results}
            score = label_scores.get("positive", 0) - label_scores.get("negative", 0)
            scores.append(round(float(score), 4))

        return scores

    except Exception as e:
        logger.error(f"Batch FinBERT failed: {e}")
        return [0.0] * len(texts)


# ── CLI test ──────────────────────────────────────────────────

if __name__ == "__main__":
    print("\nТестуємо FinBERT на фінансових текстах...")
    print("(Перший запуск завантажує модель ~30 секунд)\n")

    test_cases = [
        # Очікуємо негативний
        ("Oil prices crash amid COVID-19 fears and demand collapse",          "негативний"),
        ("Russia invades Ukraine, energy prices spike on supply disruption",  "позитивний для нафти"),
        ("OPEC+ surprises market with unexpected production increase",        "негативний для нафти"),
        # Очікуємо позитивний
        ("Strong demand recovery pushes crude oil to 3-year highs",          "позитивний"),
        ("OPEC cuts production, oil prices surge above $90 per barrel",      "позитивний"),
        # Нейтральний
        ("Oil prices remained stable as markets awaited OPEC meeting",       "нейтральний"),
        # Порівняння TextBlob vs FinBERT
        ("The company reported a loss in the fourth quarter",                "негативний"),
        ("Earnings beat expectations despite challenging market conditions", "позитивний"),
    ]

    print(f"{'Текст':<55} {'Очікується':<20} {'FinBERT':>10}")
    print("-" * 90)

    for text, expected, in test_cases:
        score = get_finbert_score(text, ticker="BZ=F")
        label = "позитивний" if score > 0.1 else "негативний" if score < -0.1 else "нейтральний"
        match = "✅" if expected.split()[0] in label else "❌"
        print(f"{text[:54]:<55} {expected:<20} {score:>+8.4f} {match}")

    print("\n✅ FinBERT тест завершено!")