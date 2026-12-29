# Hybrid Anomaly Detection System for Financial Markets

A hybrid system for detecting anomalous price movements in financial time series by combining quantitative statistical/ML detectors with text-based verification from real news. Built as a bachelor's thesis in Systems Analysis (Igor Sikorsky Kyiv Polytechnic Institute, 2026).

## Why

Most anomaly detection on financial time series relies purely on the numbers — a price spike gets flagged whether it's driven by real news or just noise. This project adds a second, independent check: does a flagged anomaly actually line up with real-world news context? Combining both signals reduces false positives and gives each flagged anomaly a plain-language explanation instead of just a score.

## What it does

- **Detects anomalies** in daily price data using four methods: Z-score, EWMA, and CUSUM (statistical) plus Isolation Forest (unsupervised ML), and aggregates their signals into a consensus score
- **Verifies anomalies against news** using FinBERT sentiment analysis over news headlines pulled from the GDELT API
- **Forecasts price movement** with ARIMAX (baseline) and a CNN-LSTM model
- **Explains each anomaly in plain language** using the Gemini LLM, instead of leaving the user with a raw score
- **Presents everything** in an interactive Streamlit dashboard

## Screenshots

![Dashboard overview](docs/screenshots/dashboard-overview.jpeg)
*Main page — price chart with consensus-flagged anomalies, ARIMAX forecast with a 95% confidence band, and key metrics (anomaly count, share of trading days, date range).*

![Sentiment tab](docs/screenshots/sentiment-tab.png)
*Forecasting models tab — ARIMAX vs. CNN-LSTM forecasts alongside the news sentiment index used as an exogenous signal, plus recent daily returns.*

![Detector distribution](docs/screenshots/detector-distribution.png)
*Detector signals over time (Z-score, EWMA, Isolation Forest, CUSUM) with a hit-rate table showing each detector's signal count, consensus confirmations, and accuracy.*

![ROC/AUC analysis](docs/screenshots/roc-auc.png)
*Detector quality evaluation — ROC curves per detector vs. the weighted consensus, with AUC scores.*

![Anomaly card with LLM explanation](docs/screenshots/anomaly-card-llm.jpeg)
*Expandable anomaly card: date, price change, confirming detectors, matched market event, a ±15-day price window, and an on-demand Gemini-generated explanation with a risk level and recommendation.*

![UAH/USD block](docs/screenshots/uah-usd-block.png)
*USD/UAH exchange rate plotted against energy-market anomalies, with a table of how the rate moved within ±3 trading days of each anomaly.*

## Data

Daily OHLCV data (2020–2026) for 5 energy-market instruments — Brent crude, diesel, RBOB gasoline, natural gas — and the USD/UAH exchange rate, sourced via the Yahoo Finance API and the NBU (National Bank of Ukraine) Open API.

## Architecture

The system works in four layers:
1. **Quantitative detection** — statistical detectors + Isolation Forest flag unusual price movements
2. **Signal aggregation** — individual detector signals are combined into one consensus anomaly score
3. **Textual verification** — FinBERT checks flagged anomalies against GDELT news sentiment for the same period
4. **Explanation generation** — Gemini turns the quantitative + textual signals into a human-readable explanation

## Tech stack

Python · pandas · scikit-learn (Isolation Forest) · statsmodels (ARIMAX) · TensorFlow/Keras (CNN-LSTM) · FinBERT (transformers) · GDELT API · Gemini API · Streamlit

## Getting started

```bash
git clone <repo-url>
cd <repo-name>
pip install -r requirements.txt
streamlit run app.py
```

> Adjust the entry-point filename and folder layout above to match the actual repo structure.

## Results

The hybrid approach was validated on the five instruments above; combining statistical/ML detection with news-based verification reduced false-positive anomaly flags compared to using quantitative detectors alone, and the Gemini-generated explanations made flagged anomalies interpretable without manually digging through news archives.

## Future work

- Expand to a wider range of assets
- Integrate real-time market data streams instead of daily batch data
- Fine-tune FinBERT on domain-specific financial text
- Explore alternative methods for aggregating detector signals

---
*Originally developed as a bachelor's thesis; adapted here as a standalone project.*
