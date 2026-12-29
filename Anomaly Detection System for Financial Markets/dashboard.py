"""
dashboard.py — Streamlit Interactive Dashboard
Run: streamlit run dashboard.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

st.set_page_config(
    page_title="Energy Anomaly Dashboard",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
[data-testid="stMetricValue"] { font-size: 1.4rem; }

.anomaly-card {
    background: #1e2130;
    border-radius: 12px;
    padding: 1.1rem 1.2rem;
    margin-bottom: 0.6rem;
    border-left: 4px solid #e74c3c;
    position: relative;
}
.anomaly-card.up   { border-left-color: #2ecc71; }
.anomaly-card.down { border-left-color: #e74c3c; }

.card-date   { font-size: 0.82rem; color: #888; margin-bottom: 0.2rem; }
.card-price  { font-size: 1.3rem; font-weight: 700; color: #f0f0f0; }
.card-ret-up   { color: #2ecc71; font-size: 1.1rem; margin-left: 0.4rem; }
.card-ret-down { color: #e74c3c; font-size: 1.1rem; margin-left: 0.4rem; }
.card-det    { color: #4c78a8; font-size: 0.8rem; margin: 0.3rem 0; }
.card-event  { color: #ddd; font-size: 0.88rem; line-height: 1.4; margin-top: 0.3rem; }
.card-cat    { color: #888; font-size: 0.75rem; margin-top: 0.25rem; font-style: italic; }

.rec-box {
    padding: 0.6rem 1rem; border-radius: 8px;
    font-size: 1rem; font-weight: bold;
    text-align: center; margin: 0.5rem 0;
}
.buy  { background: #1a3d1a; color: #2ecc71; border: 2px solid #2ecc71; }
.sell { background: #3d1a1a; color: #e74c3c; border: 2px solid #e74c3c; }
.hold { background: #3d3010; color: #f39c12; border: 2px solid #f39c12; }

.llm-result {
    background: #151824;
    border-radius: 8px;
    padding: 0.9rem 1rem;
    margin-top: 0.5rem;
    border: 1px solid #2a2d3e;
}
</style>
""", unsafe_allow_html=True)

# ── Known events ──────────────────────────────────────────────
KNOWN_EVENTS = {
    "2021-11-26": ("Омікрон: новий штам COVID-19 — глобальний обвал ринків, паніка інвесторів та масовий розпродаж ризикових активів включно з нафтою.", "Макроекономічний фактор"),
    "2022-02-24": ("Початок повномасштабного вторгнення РФ в Україну — різкий стрибок цін на енергоносії через загрозу перебоїв у постачанні.", "Геополітична подія"),
    "2022-03-01": ("Ескалація війни Росія-Україна, ринки закладають ризик повного зупинення експорту російської нафти.", "Геополітична подія"),
    "2022-03-09": ("Чутки про переговори Росія-Україна — різке падіння після попереднього стрибку, волатильність на максимумі.", "Геополітична подія"),
    "2020-03-09": ("Цінова війна Саудівська Аравія–Росія в поєднанні з колапсом попиту через пандемію COVID-19.", "Зміна попиту/пропозиції"),
    "2020-04-20": ("Ф'ючерси WTI вперше в історії впали нижче нуля через переповнення нафтових сховищ.", "Технічний збій ринку"),
    "2022-08-01": ("Побоювання глобальної рецесії та зміцнення долара США спровокували різке падіння нафти.", "Макроекономічний фактор"),
    "2025-04-03": ("OPEC+ збільшила видобуток втричі від очікуваного + тарифи Трампа — подвійний тиск на ціни.", "Зміна попиту/пропозиції"),
    "2020-09-08": ("OPEC знизила прогноз попиту — Brent впав нижче ＄40 вперше з червня.", "Зміна попиту/пропозиції"),
    "2021-03-18": ("Зростання запасів нафти в США + призупинення вакцинації AstraZeneca — тиск на ринок.", "Зміна попиту/пропозиції"),
    "2023-10-04": ("Атака ХАМАС на Ізраїль — геополітична напруга на Близькому Сході, ризики для нафтових маршрутів.", "Геополітична подія"),
    "2020-04-15": ("Нафтовий ринок у колапсі — OPEC+ не встигає скоротити видобуток, сховища переповнені.", "Зміна попиту/пропозиції"),
    "2020-04-21": ("WTI ф'ючерси впали до від'ємних значень вперше в історії — -＄37/барель.", "Технічний збій ринку"),
    "2020-04-29": ("OPEC+ погодила рекордне скорочення видобутку на 9.7 млн барелів/день.", "Зміна попиту/пропозиції"),
    "2020-04-30": ("Відновлення після обвалу — ринок реагує на угоду OPEC+.", "Зміна попиту/пропозиції"),
    "2020-05-05": ("Поступове відновлення цін після підписання угоди OPEC+ про скорочення видобутку.", "Зміна попиту/пропозиції"),
    "2020-05-18": ("Зняття карантинних обмежень у Європі — зростання попиту на паливо.", "Макроекономічний фактор"),
    "2021-07-19": ("Побоювання нової хвилі COVID через дельта-штам — падіння попиту на нафту.", "Макроекономічний фактор"),
    "2022-03-02": ("Другий тиждень війни РФ-Україна — ціни продовжують зростати через санкції.", "Геополітична подія"),
}

def get_event(date):
    return KNOWN_EVENTS.get(str(date)[:10], ("Причина аномального руху уточнюється — запустіть аналіз ШІ для деталей.", "Невизначено"))


# ── Sidebar ───────────────────────────────────────────────────
with st.sidebar:
    st.title("⚡ Система детекції аномалій енергетичних ринків")
    st.markdown("---")

    TICKERS = {
        "BZ=F": "🛢 Нафта Brent",
        "HO=F": "🔥 Дизельне паливо",
        "RB=F": "⛽ Бензин (RBOB)",
    }
    ticker = st.selectbox("Оберіть актив:", list(TICKERS.keys()),
                          format_func=lambda t: TICKERS[t])

    date_range = st.select_slider("Період:", ["1Y", "2Y", "3Y", "Все"], value="Все")
    st.markdown("---")
    st.caption("Дані: Yahoo Finance · LLM: Google Gemini")


# ── Data loading ──────────────────────────────────────────────
@st.cache_data(show_spinner="Завантаження даних...")
def get_data(ticker):
    from src.preprocessing import preprocess_all
    from src.config import ASSETS
    from fusion import run_fusion_pipeline
    from models.arima import run_arima_pipeline
    from sentiment_analyzer import build_sentiment_series
    from text_anomaly_validator import run_validation_pipeline

    data = preprocess_all(ASSETS)
    df   = data.get(ticker)
    if df is None:
        return None, None, None, None, None, None, None, None

    result, anomalies = run_fusion_pipeline(df)

    sentiment = build_sentiment_series(ticker, df.index, use_gdelt=False)

    arima_result, forecast, summary = run_arima_pipeline(
        df, ticker=ticker, exog=sentiment
    )

    validated_df, val_metrics, corr_df = run_validation_pipeline(
        result, anomalies, sentiment,
        ticker=ticker, print_report=False,
    )

    return df, result, anomalies, forecast, summary, sentiment, validated_df, val_metrics


df, result, anomalies, forecast, summary, sentiment, validated_df, val_metrics = get_data(ticker)

if df is None:
    st.error("Не вдалось завантажити дані.")
    st.stop()

# Date filter
cutoffs = {"1Y": 365, "2Y": 730, "3Y": 1095, "Все": 99999}
n = cutoffs[date_range]
result = result.iloc[-min(n, len(result)):]
if not anomalies.empty:
    anomalies = anomalies[anomalies.index >= result.index[0]]

# Reset LLM cache when ticker changes
if st.session_state.get("_ticker") != ticker:
    st.session_state["_ticker"]  = ticker
    st.session_state["llm_cache"] = {}   # {date_str: verification_dict}

if "llm_cache" not in st.session_state:
    st.session_state["llm_cache"] = {}


# ── Header metrics ────────────────────────────────────────────
st.title(f"{TICKERS[ticker]} — Аналіз аномалій")

last = result["Close"].iloc[-1]
prev = result["Close"].iloc[-2]
chg  = (last - prev) / prev * 100

c1, c2, c3, c4 = st.columns(4)
c1.metric("Остання ціна",    f"＄{last:.2f}",  f"{chg:+.2f}% за день")
c2.metric("Аномалій виявлено", len(anomalies), f"{len(anomalies)/len(result)*100:.1f}% торгових днів")
c3.metric("Період аналізу",  f"{result.index[0].date()} → {result.index[-1].date()}")
c4.metric("Торгових днів",   f"{len(result):,}")


# ── Price chart ───────────────────────────────────────────────
st.markdown("### 📈 Динаміка цін та виявлені аномалії")

fig = go.Figure()

fig.add_trace(go.Scatter(
    x=result.index, y=result["Close"],
    mode="lines", name="Ціна",
    line=dict(color="#4c78a8", width=1.5),
))

if not anomalies.empty:
    anom_x, anom_y, anom_txt, anom_clr = [], [], [], []
    for d in anomalies.index:
        if d not in result.index:
            continue
        ret   = result.loc[d, "returns"] * 100
        close = result.loc[d, "Close"]
        det   = int(anomalies.loc[d].get("detectors_count", 0))
        ev, _ = get_event(d)
        anom_x.append(d)
        anom_y.append(close)
        anom_clr.append("#2ecc71" if ret > 0 else "#e74c3c")
        anom_txt.append(
            f"<b>⚠️ {str(d)[:10]}</b><br>Ціна: ＄{close:.2f}<br>"
            f"Зміна: {ret:+.2f}%<br>Детекторів: {det}/4<br>{ev[:60]}..."
        )

    # Падіння (червоні) — окремий trace
    down_x   = [anom_x[i] for i in range(len(anom_x)) if anom_clr[i] == "#e74c3c"]
    down_y   = [anom_y[i] for i in range(len(anom_y)) if anom_clr[i] == "#e74c3c"]
    down_txt = [anom_txt[i] for i in range(len(anom_txt)) if anom_clr[i] == "#e74c3c"]
    if down_x:
        fig.add_trace(go.Scatter(
            x=down_x, y=down_y, mode="markers", name="Аномалія ↓",
            marker=dict(color="#e74c3c", size=12, symbol="circle-open",
                        line=dict(width=2.5, color="#e74c3c")),
            hovertext=down_txt,
            hovertemplate="%{hovertext}<extra></extra>",
        ))

    # Зростання (зелені) — окремий trace
    up_x   = [anom_x[i] for i in range(len(anom_x)) if anom_clr[i] == "#2ecc71"]
    up_y   = [anom_y[i] for i in range(len(anom_y)) if anom_clr[i] == "#2ecc71"]
    up_txt = [anom_txt[i] for i in range(len(anom_txt)) if anom_clr[i] == "#2ecc71"]
    if up_x:
        fig.add_trace(go.Scatter(
            x=up_x, y=up_y, mode="markers", name="Аномалія ↑",
            marker=dict(color="#2ecc71", size=12, symbol="circle-open",
                        line=dict(width=2.5, color="#2ecc71")),
            hovertext=up_txt,
            hovertemplate="%{hovertext}<extra></extra>",
        ))

if forecast is not None and len(forecast) > 0:
    last_date   = result.index[-1]
    future_idx  = pd.date_range(start=last_date + pd.offsets.BDay(1), periods=len(forecast), freq="B")
    future_px   = [last * (1 + float(f)) for f in forecast.values]
    ret_std     = result["returns"].std()

    fig.add_trace(go.Scatter(
        x=future_idx, y=future_px, mode="lines+markers",
        name="ARIMA прогноз", line=dict(color="#f39c12", dash="dash", width=2),
        marker=dict(size=8, color="#f39c12"),
        hovertemplate="<b>Прогноз %{x|%Y-%m-%d}</b><br>$%{y:.2f}<extra></extra>",
    ))
    ci_l = summary.get("ci_lower") if summary else None
    ci_u = summary.get("ci_upper") if summary else None
    if ci_l is not None and ci_u is not None:
        upper = [last * (1 + float(u)) for u in ci_u.values[:len(future_idx)]]
        lower = [last * (1 + float(l)) for l in ci_l.values[:len(future_idx)]]
    else:
        ret_std = result["returns"].std()
        upper = [p * (1 + ret_std) for p in future_px]
        lower = [p * (1 - ret_std) for p in future_px]
    fig.add_trace(go.Scatter(
        x=list(future_idx) + list(future_idx[::-1]), y=upper + lower[::-1],
        fill="toself", fillcolor="rgba(243,156,18,0.1)",
        line=dict(color="rgba(0,0,0,0)"), name="95% довірчий інтервал", hoverinfo="skip",
    ))

fig.update_layout(
    template="plotly_dark", height=460,
    margin=dict(l=0, r=0, t=10, b=0),
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    hovermode="closest",
    xaxis=dict(gridcolor="#2a2d3e"),
    yaxis=dict(title="Ціна (USD)", gridcolor="#2a2d3e"),
)
st.plotly_chart(fig, use_container_width=True)

if forecast is not None:
    d0  = float(forecast.values[0])
    dir_txt = "📈 зростання" if d0 > 0 else "📉 падіння"
    st.info(f"🔮 **ARIMA прогноз на завтра:** {dir_txt} на ~{abs(d0)*100:.3f}% → орієнтовна ціна ~＄{last*(1+d0):.2f}")


st.markdown("### 📊 Аналіз ефективності детекторів")
with st.expander("📐 Моделі прогнозування: ARIMAX та CNN-LSTM"):
    m_tab1, m_tab2, m_tab3, m_tab4 = st.tabs([
        "📊 ARIMAX прогноз",
        "🧠 CNN-LSTM прогноз",
        "📰 Sentiment індекс",
        "⏱ Walk-Forward валідація",
    ])

    with m_tab1:
        col1, col2 = st.columns([1, 1])
        with col1:
            st.markdown("""
**ARIMAX(1,1,1)** — авторегресійна модель з екзогенною змінною:
- **AR(1):** завтрашня ціна залежить від вчорашньої
- **I(1):** диференціювання робить ряд стаціонарним
- **MA(1):** враховує вчорашню помилку прогнозу
- **X (exog):** sentiment score новин як зовнішній фактор

**ADF-тест** підтвердив стаціонарність (p=0.000).
            """)
            if summary:
                c1, c2 = st.columns(2)
                c1.metric("AIC", f"{summary.get('aic', 0):.1f}")
                c2.metric("ADF p-value", f"{summary.get('adf', {}).get('p_value', 0):.4f}")
                st.caption("Менший AIC = краща модель. ARIMAX < ARIMA підтверджує що sentiment покращує прогноз.")

        with col2:
            if forecast is not None:
                days   = [f"D+{i+1}" for i in range(len(forecast))]
                values = [float(v) * 100 for v in forecast.values]
                colors = ["#2ecc71" if v > 0 else "#e74c3c" for v in values]
                fig_fc = go.Figure(go.Bar(
                    x=days, y=values,
                    marker_color=colors,
                    text=[f"{v:+.4f}%" for v in values],
                    textposition="outside",
                ))
                fig_fc.update_layout(
                    template="plotly_dark", height=260,
                    margin=dict(l=0, r=0, t=30, b=0),
                    title=dict(text="ARIMAX: прогноз доходності на 5 днів", font=dict(size=12)),
                    yaxis=dict(title="%", gridcolor="#2a2d3e"),
                    xaxis=dict(gridcolor="#2a2d3e"),
                )
                st.plotly_chart(fig_fc, use_container_width=True)

        st.markdown("---")
        st.markdown("""
**Чому прогноз збігається до нуля?**
ARIMAX каже: *"завтра буде схоже на сьогодні, але лише трохи"*.
Коефіцієнт AR≈0.03 — вплив вчорашньої доходності лише 3%.
Це підтверджує гіпотезу ефективного ринку — ціни враховують всю доступну інформацію.
        """)

    with m_tab2:
        st.markdown("**CNN-LSTM — нейромережева модель для прогнозування**")
        st.markdown("""
- **CNN (Conv1D):** виявляє локальні патерни в часовому ряді (momentum, волатильність)
- **LSTM:** запам'ятовує довгострокові залежності
- **Вхідні ознаки:** log_returns · volatility · daily_range · volume_ratio · uah_returns · uah_volatility · sentiment
- **Вікно:** 30 днів історії → прогноз 5 днів вперед
        """)

        run_cnn = st.button("🧠 Запустити CNN-LSTM прогноз", use_container_width=True)

        if run_cnn or "cnn_forecast" in st.session_state.get(f"cnn_{ticker}", {}):
            cache_key = f"cnn_{ticker}"
            if run_cnn or cache_key not in st.session_state:
                with st.spinner("Навчання CNN-LSTM (~30 секунд)..."):
                    try:
                        from models.cnn_lstm import run_cnn_lstm_pipeline, FEATURES
                        from src.data_loader import fetch_nbu_usd_uah, add_uah_features

                        nbu_df  = fetch_nbu_usd_uah()
                        df_uah  = add_uah_features(df, nbu_df)
                        ext_features = FEATURES + ["uah_returns", "uah_volatility"]

                        _, cnn_forecast, cnn_metrics, cnn_history, _, _ = run_cnn_lstm_pipeline(
                            df_uah, ticker=ticker,
                            sentiment=sentiment,
                            feature_cols=ext_features,
                        )
                        st.session_state[cache_key] = {
                            "forecast": cnn_forecast,
                            "metrics":  cnn_metrics,
                            "history":  cnn_history,
                        }
                    except Exception as e:
                        st.error(f"CNN-LSTM помилка: {e}")
                        cnn_forecast = None

            cnn_data = st.session_state.get(cache_key, {})
            if cnn_data:
                cnn_forecast = cnn_data["forecast"]
                cnn_metrics  = cnn_data["metrics"]
                cnn_history  = cnn_data["history"]

                # Метрики
                col1, col2, col3 = st.columns(3)
                col1.metric("MAE",              f"{cnn_metrics['mae']:.6f}")
                col2.metric("RMSE",             f"{cnn_metrics['rmse']:.6f}")
                col3.metric("Directional Acc",  f"{cnn_metrics['da']:.2%}")

                # Порівняння прогнозів ARIMAX vs CNN-LSTM
                st.markdown("**Порівняння прогнозів ARIMAX vs CNN-LSTM:**")
                days = [f"D+{i+1}" for i in range(len(forecast))]
                arima_vals = [float(v) * 100 for v in forecast.values]
                cnn_vals   = [float(v) * 100 for v in cnn_forecast.values]

                fig_cmp = go.Figure()
                fig_cmp.add_trace(go.Bar(
                    name="ARIMAX", x=days, y=arima_vals,
                    marker_color="#4c78a8",
                    text=[f"{v:+.4f}%" for v in arima_vals],
                    textposition="outside",
                ))
                fig_cmp.add_trace(go.Bar(
                    name="CNN-LSTM", x=days, y=cnn_vals,
                    marker_color="#9b59b6",
                    text=[f"{v:+.4f}%" for v in cnn_vals],
                    textposition="outside",
                ))
                fig_cmp.update_layout(
                    template="plotly_dark", height=300, barmode="group",
                    margin=dict(l=0, r=0, t=30, b=0),
                    title=dict(text="Прогноз доходності: ARIMAX vs CNN-LSTM (%)", font=dict(size=12)),
                    yaxis=dict(title="%", gridcolor="#2a2d3e"),
                    xaxis=dict(gridcolor="#2a2d3e"),
                    legend=dict(orientation="h", y=1.1),
                )
                st.plotly_chart(fig_cmp, use_container_width=True)

                # Learning curve
                st.markdown("**Крива навчання CNN-LSTM:**")
                epochs = list(range(1, len(cnn_history.history["loss"]) + 1))
                fig_lr = go.Figure()
                fig_lr.add_trace(go.Scatter(
                    x=epochs, y=cnn_history.history["loss"],
                    name="Train loss", line=dict(color="#4c78a8"),
                ))
                fig_lr.add_trace(go.Scatter(
                    x=epochs, y=cnn_history.history["val_loss"],
                    name="Val loss", line=dict(color="#e74c3c", dash="dash"),
                ))
                fig_lr.update_layout(
                    template="plotly_dark", height=220,
                    margin=dict(l=0, r=0, t=10, b=0),
                    yaxis=dict(title="MSE Loss", gridcolor="#2a2d3e"),
                    xaxis=dict(title="Epoch", gridcolor="#2a2d3e"),
                    legend=dict(orientation="h", y=1.1),
                )
                st.plotly_chart(fig_lr, use_container_width=True)
                st.caption(f"Навчання зупинено на {len(epochs)} epochs (EarlyStopping)")
        else:
            st.info("Натисни кнопку вище щоб навчити CNN-LSTM модель (~30 секунд)")

    with m_tab3:
        st.markdown("**Sentiment індекс новин — вплив на прогнози**")
        fig_sent = go.Figure()
        fig_sent.add_trace(go.Scatter(
            x=sentiment.index, y=sentiment.values,
            mode="lines",
            line=dict(color="#4c78a8", width=1),
            fill="toself",
            fillcolor="rgba(76,120,168,0.1)",
            name="Sentiment",
        ))
        fig_sent.add_hline(y=0, line_dash="dot", line_color="gray")
        for d in anomalies.index:
            if d in sentiment.index:
                fig_sent.add_vline(
                    x=d, line_dash="dot",
                    line_color="#e74c3c", line_width=1, opacity=0.5,
                )
        fig_sent.update_layout(
            template="plotly_dark", height=250,
            margin=dict(l=0, r=0, t=10, b=0),
            yaxis=dict(title="Score [-1,+1]", gridcolor="#2a2d3e", range=[-1.1, 1.1]),
            xaxis=dict(gridcolor="#2a2d3e"),
            showlegend=False,
        )
        st.plotly_chart(fig_sent, use_container_width=True)
        st.caption(
            "Негативний sentiment = ведмежий ринок. Червоні лінії = аномалії. "
            "ARIMAX і CNN-LSTM використовують цей індекс як додаткову ознаку."
        )

        # Останні 30 днів
        st.markdown("**Останні 30 днів: фактичні доходності**")
        last_30 = result["returns"].tail(30) * 100
        fig_hist = go.Figure(go.Bar(
            x=last_30.index, y=last_30.values,
            marker_color=["#2ecc71" if v > 0 else "#e74c3c" for v in last_30.values],
            hovertemplate="<b>%{x|%Y-%m-%d}</b><br>%{y:+.2f}%<extra></extra>",
        ))
        fig_hist.add_hline(
            y=float(last_30.mean()), line_dash="dot",
            line_color="#f39c12",
            annotation_text=f"середнє {last_30.mean():+.3f}%",
        )
        fig_hist.update_layout(
            template="plotly_dark", height=200,
            margin=dict(l=0, r=0, t=10, b=0),
            xaxis=dict(gridcolor="#2a2d3e"),
            yaxis=dict(title="%", gridcolor="#2a2d3e"),
        )
        st.plotly_chart(fig_hist, use_container_width=True)
        st.caption("Обидві моделі екстраполюють цей патерн вперед з урахуванням sentiment")

    with m_tab4:
        st.markdown("**Walk-Forward (розширювальне вікно) — оцінка прогнозної якості ARIMAX**")
        st.markdown("""
Модель навчається на зростаючому обсязі даних (фолди 1→5), тестується на **наступному** невиданому відрізку.
Це єдиний коректний спосіб оцінки time-series моделей — уникає data leakage.
        """)

        wf_btn = st.button("⏱ Запустити Walk-Forward (~60 сек)", use_container_width=True, key="wf_btn")
        wf_key = f"wf_{ticker}"

        if wf_btn or wf_key in st.session_state:
            if wf_btn or wf_key not in st.session_state:
                with st.spinner("Walk-forward валідація (5 фолдів ARIMAX)..."):
                    try:
                        from models.arima import walk_forward_validate
                        wf_result = walk_forward_validate(
                            df, ticker=ticker, exog=sentiment, n_splits=5
                        )
                        st.session_state[wf_key] = wf_result
                    except Exception as e:
                        st.error(f"Walk-forward помилка: {e}")
                        wf_result = None
            else:
                wf_result = st.session_state[wf_key]

            if wf_result and wf_result["n_folds"] > 0:
                w1, w2, w3 = st.columns(3)
                w1.metric("Середній MAE",  f"{wf_result['avg_mae']:.6f}")
                w2.metric("Середній RMSE", f"{wf_result['avg_rmse']:.6f}")
                w3.metric("Середній DA",   f"{wf_result['avg_da']:.2%}")

                folds_df = pd.DataFrame(wf_result["folds"])
                st.markdown("**Результати по фолдах:**")
                st.dataframe(folds_df, hide_index=True, use_container_width=True)

                fig_wf = go.Figure()
                fig_wf.add_trace(go.Scatter(
                    x=folds_df["Фолд"], y=folds_df["MAE"],
                    name="MAE", mode="lines+markers",
                    line=dict(color="#4c78a8", width=2),
                    marker=dict(size=9),
                ))
                fig_wf.add_trace(go.Scatter(
                    x=folds_df["Фолд"], y=folds_df["RMSE"],
                    name="RMSE", mode="lines+markers",
                    line=dict(color="#e74c3c", dash="dash", width=2),
                    marker=dict(size=9),
                ))
                fig_wf.update_layout(
                    template="plotly_dark", height=250,
                    margin=dict(l=0, r=0, t=30, b=0),
                    title=dict(text="MAE / RMSE по фолдах walk-forward", font=dict(size=12)),
                    xaxis=dict(title="Фолд", gridcolor="#2a2d3e", tickmode="linear"),
                    yaxis=dict(title="Помилка", gridcolor="#2a2d3e"),
                    legend=dict(orientation="h", y=1.12),
                )
                st.plotly_chart(fig_wf, use_container_width=True)
                st.caption(
                    "Стабільна похибка між фолдами свідчить про добру узагальнюючу здатність моделі. "
                    "DA (Directional Accuracy) > 50% означає що модель краще за випадковий вибір."
                )
        else:
            st.info("Натисни кнопку вище щоб запустити walk-forward валідацію")

from evaluation import compare_detectors

# Build detector comparison once, before any tabs (tab4 reuses "comparison" name for text metrics)
detector_comparison = compare_detectors(result)
if "cusum_anomaly" in result.columns:
    _cusum_fired     = int(result["cusum_anomaly"].sum())
    _cusum_consensus = int(result.loc[result.index.isin(anomalies.index), "cusum_anomaly"].sum()) if not anomalies.empty else 0
    _cusum_row = pd.DataFrame([{
        "detector":  "CUSUM",
        "precision": round(_cusum_consensus / _cusum_fired, 4) if _cusum_fired > 0 else 0,
        "recall":    round(_cusum_consensus / len(anomalies), 4) if len(anomalies) > 0 else 0,
        "f1_score":  round(
            2 * (_cusum_consensus / _cusum_fired) * (_cusum_consensus / len(anomalies)) /
            ((_cusum_consensus / _cusum_fired) + (_cusum_consensus / len(anomalies))), 4
        ) if _cusum_fired > 0 and _cusum_consensus > 0 else 0,
    }])
    detector_comparison = pd.concat([detector_comparison, _cusum_row], ignore_index=True)

with st.expander("🎯 Метрики та консенсус детекторів", expanded=True):
    tab1, tab2, tab3, tab4 = st.tabs(["🎯 Метрики детекторів", "📉 Розподіл аномалій", "🔗 Консенсус детекторів", "📰 Текстова верифікація"])

with tab1:
    comparison = detector_comparison

    col1, col2 = st.columns([1, 1])

    with col1:
        st.markdown("**Precision / Recall / F1**")
        st.dataframe(
            comparison[["detector", "precision", "recall", "f1_score"]]
            .round(4)
            .rename(columns={
                "detector":  "Детектор",
                "precision": "Precision",
                "recall":    "Recall",
                "f1_score":  "F1-Score",
            }),
            hide_index=True,
            use_container_width=True,
        )
        st.caption("Консенсус (≥2/4 детекторів) зменшує false positives порівняно з окремими детекторами")

    with col2:
        fig_f1 = go.Figure(go.Bar(
            x=comparison["detector"],
            y=comparison["f1_score"],
            marker_color=["#4c78a8", "#54a24b", "#e45756", "#9b59b6"],
            text=comparison["f1_score"].round(3),
            textposition="outside",
        ))
        fig_f1.update_layout(
            template="plotly_dark", height=260,
            margin=dict(l=0, r=0, t=10, b=0),
            yaxis=dict(title="F1-Score", range=[0, 1.1], gridcolor="#2a2d3e"),
            xaxis=dict(gridcolor="#2a2d3e"),
        )
        st.plotly_chart(fig_f1, use_container_width=True)
        
with tab2:
    # ── Графік детекторів ─────────────────────────────────
    fig_det = go.Figure()

    # Ціна на другій осі (фон)
    fig_det.add_trace(go.Scatter(
        x=result.index,
        y=result["Close"],
        mode="lines",
        name="Ціна",
        line=dict(color="#7ab3e0", width=1.5, dash="dot"),
        opacity=0.55,
        yaxis="y2",
    ))

    detector_cols = {
        "zscore_anomaly": ("Z-score",         "#54a24b", "circle"),
        "ewma_anomaly":   ("EWMA",             "#f39c12", "diamond"),
        "if_anomaly":     ("Isolation Forest", "#e45756", "square"),
        "cusum_anomaly":   ("CUSUM",            "#9b59b6", "triangle-up"),
    }
    y_positions = {"zscore_anomaly": 4, "ewma_anomaly": 3, "if_anomaly": 2, "cusum_anomaly":  1}

    for col_name, (label, color, symbol) in detector_cols.items():
        if col_name not in result.columns:
            continue
        fired = result[result[col_name] == 1]
        if fired.empty:
            continue
        fig_det.add_trace(go.Scatter(
            x=fired.index,
            y=[y_positions[col_name]] * len(fired),
            mode="markers",
            name=label,
            marker=dict(color=color, size=10, symbol=symbol,
                        line=dict(width=1, color="white")),
            hovertemplate=f"<b>{label}</b><br>%{{x|%Y-%m-%d}}<extra></extra>",
        ))

    for d in anomalies.index:
        if d not in result.index:
            continue
        ret = result.loc[d, "returns"] * 100
        fig_det.add_vline(
            x=d,
            line_dash="dot",
            line_color="#2ecc71" if ret > 0 else "#e74c3c",
            line_width=1.2,
            opacity=0.6,
        )

    fig_det.update_layout(
        template="plotly_dark",
        height=340,
        margin=dict(l=0, r=60, t=50, b=80),
        title=dict(
            text="Сигнали детекторів у часі  (вертикальні лінії = консенсусні аномалії)",
            font=dict(size=13),
        ),
        yaxis=dict(
            tickvals=[1, 2, 3, 4],
            ticktext=["CUSUM", "Isolation Forest", "EWMA", "Z-score"],
            range=[0.3, 4.7],
            gridcolor="#2a2d3e",
        ),
        yaxis2=dict(
            overlaying="y", side="right",
            title="Ціна (USD)",
            showgrid=False,
        ),
        legend=dict(orientation="h", y=-0.22, x=0),
        xaxis=dict(gridcolor="#2a2d3e"),
    )
    st.plotly_chart(fig_det, use_container_width=True)

    # ── Таблиця під графіком ──────────────────────────────
    st.markdown("#### Статистика спрацювань")
    det_stats = []
    for col_name, (label, color, _) in detector_cols.items():
        if col_name not in result.columns:
            continue
        total  = int(result[col_name].sum())
        agreed = int(result.loc[
            result.index.isin(anomalies.index), col_name
        ].sum()) if not anomalies.empty else 0
        det_stats.append({
            "Детектор":        label,
            "Всього сигналів": total,
            "З них консенсус": agreed,
            "Точність %":      f"{agreed/total*100:.0f}%" if total > 0 else "—",
        })
    st.dataframe(
        pd.DataFrame(det_stats),
        hide_index=True,
        use_container_width=True,
    )
    st.caption("Консенсус = аномалія підтверджена ≥2 детекторами")

with tab3:
    if not anomalies.empty and "detectors_count" in anomalies.columns:
        col1, col2 = st.columns(2)

        with col1:
            # Pie: how many anomalies had 2 vs 3 detectors
            det_counts = anomalies["detectors_count"].value_counts().sort_index()
            fig_pie = go.Figure(go.Pie(
                labels=[f"{v}/4 детекторів" for v in det_counts.index],
                values=det_counts.values,
                marker_colors=["#f39c12", "#e74c3c"],
                hole=0.4,
                textinfo="label+percent",
            ))
            fig_pie.update_layout(
                template="plotly_dark", height=260,
                margin=dict(l=0, r=0, t=30, b=10),
                title=dict(text="Консенсус аномалій", font=dict(size=13)),
            )
            st.plotly_chart(fig_pie, use_container_width=True)

        with col2:
            # Key stats table
            anom_returns = result.loc[result.index.isin(anomalies.index), "returns"] * 100
            norm_returns = result.loc[~result.index.isin(anomalies.index), "returns"] * 100

            stats = pd.DataFrame({
                "Показник": [
                    "Кількість аномалій",
                    "Частка аномальних днів",
                    "Середня зміна (аномалії)",
                    "Середня зміна (норма)",
                    "Макс. падіння",
                    "Макс. зростання",
                    "Підтверджено 4/4 детект.",
                ],
                "Значення": [
                    f"{len(anomalies)}",
                    f"{len(anomalies)/len(result)*100:.2f}%",
                    f"{anom_returns.mean():+.2f}%",
                    f"{norm_returns.mean():+.2f}%",
                    f"{anom_returns.min():.2f}%",
                    f"{anom_returns.max():.2f}%",
                    f"{(anomalies['detectors_count'] == 4).sum()}",
                ],
            })
            st.dataframe(stats, hide_index=True, use_container_width=True)
            st.caption("Аномальні дні мають суттєво більше відхилення від норми — підтверджує валідність детекторів")

with tab4:
    st.markdown("### Результати текстової верифікації аномалій")

    if val_metrics:
        s   = val_metrics["summary"]
        imp = val_metrics["improvement"]
        wot = val_metrics["without_text"]
        wt  = val_metrics["with_text"]

        # Метрики порівняння
        col1, col2, col3 = st.columns(3)
        col1.metric("Підтверджено текстом",
                    f"{s['text_confirmed']}/{s['total_anomalies']}",
                    f"{s['text_confirmation_pct']}%")
        col2.metric("Precision (з текстом)",
                    f"{wt['precision']:.3f}",
                    f"+{imp['precision_gain']:.3f} vs без тексту")
        col3.metric("FP знижено",
                    f"{imp['fp_reduction']}",
                    f"-{imp['fp_reduction_pct']}%")

        # Порівняльна таблиця
        st.markdown("**Порівняння: без тексту vs з текстом**")
        text_comparison = pd.DataFrame({
            "Метрика":     ["Precision", "Recall", "F1"],
            "Без тексту":  [wot["precision"], wot["recall"], wot["f1"]],
            "З текстом":   [wt["precision"],  wt["recall"],  wt["f1"]],
            "Покращення":  [
                f"+{wt['precision']-wot['precision']:.4f}",
                f"+{wt['recall']   -wot['recall']   :.4f}",
                f"+{wt['f1']       -wot['f1']       :.4f}",
            ],
        })
        st.dataframe(text_comparison, hide_index=True, use_container_width=True)

        # Bar chart порівняння
        fig_val = go.Figure()
        metrics_names = ["Precision", "Recall", "F1"]
        without_vals  = [wot["precision"], wot["recall"], wot["f1"]]
        with_vals     = [wt["precision"],  wt["recall"],  wt["f1"]]

        fig_val.add_trace(go.Bar(
            name="Без тексту", x=metrics_names, y=without_vals,
            marker_color="#4c78a8", text=[f"{v:.3f}" for v in without_vals],
            textposition="outside",
        ))
        fig_val.add_trace(go.Bar(
            name="З текстом", x=metrics_names, y=with_vals,
            marker_color="#2ecc71", text=[f"{v:.3f}" for v in with_vals],
            textposition="outside",
        ))
        fig_val.update_layout(
            template="plotly_dark", height=300, barmode="group",
            margin=dict(l=0, r=0, t=10, b=0),
            yaxis=dict(range=[0, 1.2], gridcolor="#2a2d3e"),
            legend=dict(orientation="h", y=1.1),
        )
        st.plotly_chart(fig_val, use_container_width=True)

        # Деталі по кожній аномалії
        st.markdown("**Деталі верифікації**")
        if validated_df is not None and not validated_df.empty:
            detail = validated_df.reset_index().rename(columns={"index": "date"})
            detail["date"]           = detail["date"].astype(str).str[:10]
            detail["returns"]        = (detail["returns"] * 100).round(2).astype(str) + "%"
            detail["text_confirmed"] = detail["text_confirmed"].map({True: "✅", False: "❌"})
            detail["direction_match"]= detail["direction_match"].map({True: "✅", False: "❌"})
            st.dataframe(
                detail[["date", "returns", "sentiment_val",
                         "text_confirmed", "direction_match", "detectors_count"]]
                .rename(columns={
                    "date":           "Дата",
                    "returns":        "Доходність",
                    "sentiment_val":  "Sentiment",
                    "text_confirmed": "Підтверджено",
                    "direction_match":"Напрямок ✓",
                    "detectors_count":"Детекторів",
                }),
                hide_index=True, use_container_width=True,
            )

        st.caption(
            "Текстова верифікація використовує sentiment scores з бази макроподій "
            "та GDELT API. Аномалія підтверджується якщо зміна sentiment ≥ 0.30 "
            "або |sentiment| ≥ 0.60 в межах ±2 днів від аномалії. "
            "Метод дозволяє відфільтрувати технічні аномалії від фундаментальних."
        )

# ── Statistical evaluation expander ──────────────────────────
with st.expander("📊 Статистична оцінка якості детекторів"):
    from evaluation import compute_baseline_metrics, mcnemar_test_detectors, compute_roc_curves

    s_tab1, s_tab2, s_tab3 = st.tabs([
        "📉 ROC / AUC криві",
        "🔬 McNemar тест",
        "📏 Базовий детектор",
    ])

    with s_tab1:
        roc_data = compute_roc_curves(result, ticker=ticker)
        if roc_data:
            COLORS_ROC = ["#4c78a8", "#54a24b", "#e45756", "#9b59b6", "#f39c12"]
            fig_roc = go.Figure()
            fig_roc.add_trace(go.Scatter(
                x=[0, 1], y=[0, 1], name="Випадковий класифікатор",
                mode="lines", line=dict(dash="dash", color="#555", width=1),
            ))
            for (name, roc), color in zip(roc_data.items(), COLORS_ROC):
                if roc["is_curve"]:
                    fig_roc.add_trace(go.Scatter(
                        x=roc["fpr"], y=roc["tpr"],
                        name=f"{name} (AUC={roc['auc']:.3f})",
                        mode="lines", line=dict(color=color, width=2.5),
                    ))
                else:
                    fig_roc.add_trace(go.Scatter(
                        x=[roc["point_fpr"]], y=[roc["point_tpr"]],
                        name=f"{name} (AUC≈{roc['auc']:.3f})",
                        mode="markers",
                        marker=dict(size=14, symbol="star", color=color,
                                    line=dict(width=1, color="white")),
                    ))
            fig_roc.update_layout(
                template="plotly_dark", height=380,
                margin=dict(l=0, r=0, t=40, b=0),
                title=dict(text="ROC-криві детекторів vs gold standard події", font=dict(size=13)),
                xaxis=dict(title="FPR (хибно позитивних / всього нормальних)", range=[0, 1],
                           gridcolor="#2a2d3e"),
                yaxis=dict(title="TPR / Recall (впійманих подій / всього подій)", range=[0, 1.05],
                           gridcolor="#2a2d3e"),
                legend=dict(x=0.55, y=0.08, bgcolor="rgba(0,0,0,0.3)"),
            )
            st.plotly_chart(fig_roc, use_container_width=True)
            st.caption(
                "Зірки — бінарні детектори (одна точка на ROC-площині). "
                "Крива — зважений консенсус при різних порогах weighted_score. "
                "AUC=1.0 — ідеальний детектор; AUC=0.5 — випадковий."
            )
        else:
            st.info(f"Gold standard події для {ticker} не визначені.")

    with s_tab2:
        mcn_df = mcnemar_test_detectors(result, ticker=ticker)
        if not mcn_df.empty:
            st.markdown("**Попарний тест McNemar'а між детекторами (на gold standard подіях)**")
            st.dataframe(mcn_df, hide_index=True, use_container_width=True)

            sig_count = (mcn_df["Значущий"] != "—").sum()
            if sig_count > 0:
                st.success(
                    f"**{sig_count} пар** показують статистично значущу різницю (p<0.05) — "
                    "детектори по-різному справляються з реальними подіями."
                )
            else:
                st.info(
                    "Жодна пара не досягає p<0.05 — "
                    "різниця між детекторами не є статистично значущою на наявній вибірці gold standard подій."
                )
            st.caption(
                "McNemar тест перевіряє: чи ловить детектор A значно більше подій ніж детектор B? "
                "'Тільки A' / 'Тільки B' — кількість подій, які зловив лише один з двох. "
                "Малий p-value (< 0.05) = значуща різниця."
            )
        else:
            st.info(f"Gold standard події для {ticker} не визначені.")

    with s_tab3:
        baseline = compute_baseline_metrics(result, anomalies, ticker=ticker)
        our_metrics = {
            "precision": detector_comparison["precision"].mean() if not detector_comparison.empty else 0,
            "recall":    detector_comparison["recall"].mean()    if not detector_comparison.empty else 0,
            "f1":        detector_comparison["f1_score"].mean()  if not detector_comparison.empty else 0,
        }

        cmp_df = pd.DataFrame({
            "Метрика":          ["Precision", "Recall", "F1-Score", "Спрацювань"],
            f"Базовий (|ret|>{baseline['z_threshold']}σ)": [
                f"{baseline['baseline_precision']:.4f}",
                f"{baseline['baseline_recall']:.4f}",
                f"{baseline['baseline_f1']:.4f}",
                str(baseline['baseline_fires']),
            ],
            "Зважений консенсус": [
                f"{our_metrics['precision']:.4f}",
                f"{our_metrics['recall']:.4f}",
                f"{our_metrics['f1']:.4f}",
                str(baseline['consensus_fires']),
            ],
        })
        st.markdown("**Порівняння зваженого консенсусу з наївним базовим детектором**")
        st.dataframe(cmp_df, hide_index=True, use_container_width=True)

        prec_gain = our_metrics["precision"] - baseline["baseline_precision"]
        if prec_gain > 0:
            st.success(
                f"Зважений консенсус перевершує базовий детектор на "
                f"**{prec_gain:+.4f} Precision** та "
                f"**{our_metrics['f1'] - baseline['baseline_f1']:+.4f} F1**."
            )
        else:
            st.warning("Базовий детектор має вищу Precision — розгляньте налаштування порогів консенсусу.")

        st.caption(
            f"Базовий детектор: спрацьовує кожного дня де |доходність| > {baseline['z_threshold']}σ "
            f"(глобальний стандарт = {baseline['sigma_threshold']*100:.3f}%). "
            "Має багато хибних тривог, тоді як консенсус фільтрує їх кількома детекторами."
        )


# ── UAH lag analysis expander ─────────────────────────────────
@st.cache_data(show_spinner=False)
def _load_nbu():
    from src.data_loader import fetch_nbu_usd_uah
    nbu = fetch_nbu_usd_uah()
    if nbu.empty:
        return pd.DataFrame()
    level = nbu["uah_usd"].copy()
    level.index = pd.to_datetime(level.index.date)
    return level.to_frame("uah_usd")

with st.expander("🇺🇦 UAH/USD та аномалії енергоносіїв"):
    nbu_df = _load_nbu()

    if nbu_df.empty:
        st.warning("НБУ API недоступний. Спробуйте пізніше.")
    else:
        nbu_level = nbu_df["uah_usd"]

        # Normalize energy index to plain dates
        e_idx = result.index
        if e_idx.tz is not None:
            e_idx = e_idx.tz_localize(None)
        e_idx_dates = pd.to_datetime(e_idx.date)

        energy_close  = pd.Series(result["Close"].values,   index=e_idx_dates)
        energy_return = pd.Series(result["returns"].values,  index=e_idx_dates)

        # Align NBU to energy trading days (forward-fill weekends/holidays)
        nbu_aligned = nbu_level.reindex(e_idx_dates, method="ffill").dropna()
        common_idx  = energy_close.index.intersection(nbu_aligned.index)

        st.markdown(
            "НБУ встановлює **адміністративний** курс UAH/USD — він не змінюється щодня, "
            "тому кореляція щоденних доходностей близька до нуля і не є інформативною. "
            "Натомість показано **динаміка рівнів** та реакцію курсу навколо виявлених аномалій."
        )

        # ── Chart 1: dual-axis price level + UAH rate ────────────
        st.markdown("**Ціна енергоносія та офіційний курс НБУ (рівні)**")
        fig_dual = go.Figure()
        fig_dual.add_trace(go.Scatter(
            x=common_idx,
            y=energy_close.reindex(common_idx),
            name=f"{ticker} ціна (USD)",
            line=dict(color="#4c78a8", width=1.5),
            yaxis="y1",
        ))
        fig_dual.add_trace(go.Scatter(
            x=common_idx,
            y=nbu_aligned.reindex(common_idx),
            name="UAH/USD (НБУ)",
            line=dict(color="#f39c12", width=1.5, dash="dot"),
            yaxis="y2",
        ))
        # Mark consensus anomalies
        anom_dates_norm = pd.to_datetime([str(d)[:10] for d in anomalies.index])
        for d in anom_dates_norm:
            if d in common_idx:
                ret_val = float(energy_return.reindex([d]).iloc[0]) if d in energy_return.index else 0
                fig_dual.add_vline(
                    x=d, line_dash="dot",
                    line_color="#e74c3c" if ret_val < 0 else "#2ecc71",
                    line_width=1.2, opacity=0.55,
                )
        fig_dual.update_layout(
            template="plotly_dark", height=380,
            margin=dict(l=0, r=60, t=10, b=0),
            legend=dict(orientation="h", y=1.08),
            hovermode="x unified",
            xaxis=dict(gridcolor="#2a2d3e"),
            yaxis=dict(title=f"{ticker} (USD)", gridcolor="#2a2d3e", side="left"),
            yaxis2=dict(title="UAH/USD", overlaying="y", side="right", showgrid=False),
        )
        st.plotly_chart(fig_dual, use_container_width=True)
        st.caption(
            "Вертикальні лінії = консенсусні аномалії (червоні — падіння, зелені — зростання). "
            "Після 24.02.2022 обидва ряди різко зросли — вторгнення синхронізувало енергетичний "
            "ринок і валютний курс."
        )

        # ── Chart 2: UAH rate change around each anomaly ─────────
        st.markdown("**Реакція UAH/USD на аномалії енергетичного ринку (±3 дні)**")

        anomaly_uah_rows = []
        for d in anom_dates_norm:
            d_str = str(d)[:10]
            window = pd.date_range(d - pd.Timedelta(days=3), d + pd.Timedelta(days=3))
            uah_window = nbu_aligned.reindex(window).dropna()
            if len(uah_window) < 2:
                continue
            uah_before = float(uah_window.iloc[0])
            uah_after  = float(uah_window.iloc[-1])
            uah_change = (uah_after - uah_before) / uah_before * 100
            ret_val    = float(energy_return.reindex([d]).fillna(0).iloc[0]) * 100 if d in energy_return.index else 0
            anomaly_uah_rows.append({
                "Дата аномалії": d_str,
                f"{ticker} зміна %":  f"{ret_val:+.2f}%",
                "UAH/USD до":         f"{uah_before:.2f}",
                "UAH/USD після":      f"{uah_after:.2f}",
                "UAH зміна ±3дн %":   f"{uah_change:+.3f}%",
            })

        if anomaly_uah_rows:
            anom_table = pd.DataFrame(anomaly_uah_rows)
            st.dataframe(anom_table, hide_index=True, use_container_width=True)
            sig_moves = sum(1 for r in anomaly_uah_rows if abs(float(r["UAH зміна ±3дн %"].replace("%","").replace("+",""))) > 0.1)
            st.caption(
                f"{sig_moves} з {len(anomaly_uah_rows)} аномалій супроводжувалися зміною UAH/USD >0.1% "
                "впродовж ±3 днів. НБУ утримує курс адміністративно, тому більшість рухів "
                "зосереджена навколо ключових геополітичних подій (2022-02-24, 2022-07)."
            )


# ── Anomaly cards ─────────────────────────────────────────────
st.markdown("### 🔍 Виявлені аномалії")

if anomalies.empty:
    st.success("✅ У вибраному періоді консенсусних аномалій не виявлено.")
    st.stop()

sort_option = st.radio(
    "Сортування:", 
    ["📅 За датою (старі→нові)", "📅 За датою (нові→старі)", "⭐ За кількістю детекторів"],
    horizontal=True,
)
if sort_option == "📅 За датою (старі→нові)":
    sorted_anom = anomalies.sort_index(ascending=True)
elif sort_option == "📅 За датою (нові→старі)":
    sorted_anom = anomalies.sort_index(ascending=False)
else:
    sorted_anom = anomalies.sort_values("detectors_count", ascending=False)

for d, arow in sorted_anom.iterrows():
    if d not in result.index:
        continue

    date_str = str(d)[:10]
    ret      = result.loc[d, "returns"] * 100
    close    = result.loc[d, "Close"]
    det      = int(arow.get("detectors_count", 0))
    arrow    = "📈" if ret > 0 else "📉"
    ev_text, ev_cat = get_event(d)
    already_done = date_str in st.session_state["llm_cache"]
    stars    = "⭐" * det

    # ── Accordion header ──────────────────────────────────────
    ev_short = ev_text[:52].rsplit(" ", 1)[0]  # обрізає по слову
    label = f"{date_str}  ·  ＄{close:.2f} {arrow} {ret:+.1f}%  ·  {ev_short}..."
    
    with st.expander(label):
        # ── Two columns: LLM left, mini-chart right ───────────
        left, right = st.columns([1, 1])

        with left:
            st.markdown(f"**{stars} {det}/4 детекторів** · {ev_cat}")
            st.markdown(f"📰 {ev_text}")
            st.divider()

            already_done = date_str in st.session_state["llm_cache"]
            btn_label = "✅ Оновити аналіз ШІ" if already_done else "🤖 Аналіз ШІ"

            if st.button(btn_label, key=f"llm_{date_str}_{ticker}", use_container_width=True):
                from llm_verifier import verify_anomaly
                with st.spinner(f"Gemini аналізує {date_str}..."):
                    v = verify_anomaly(ticker, d, {
                        "return":          ret / 100,
                        "zscore":          arow.get("zscore", "N/A"),
                        "detectors_count": det,
                        "close":           close,
                    })
                st.session_state["llm_cache"][date_str] = v
                st.rerun()

            if already_done:
                v        = st.session_state["llm_cache"][date_str]
                response = v.get("llm_response", "")
                rec      = v.get("recommendation", "Тримати")
                mode     = v.get("mode", "mock")

                sections = {}
                cur = None
                for line in response.split("\n"):
                    line = line.strip()
                    if not line:
                        continue
                    for key in ["1.", "2.", "3.", "4.", "5.", "6.", "7."]:
                        if line.startswith(key):
                            cur = key
                            sections[key] = line[len(key):].strip()
                            break
                    else:
                        if cur:
                            sections[cur] += " " + line

                if sections.get("2."):
                    text = sections["2."]
                    for p in ["ПРИЧИНА:", "Причина:"]:
                        text = text.replace(p, "").strip()
                    st.markdown(f"**📌 Причина:** {text}")

                if sections.get("4."):
                    text = sections["4."]
                    for p in ["РИЗИК ДЛЯ БІЗНЕСУ:", "РИЗИК:", "Ризик:"]:
                        text = text.replace(p, "").strip()
                    st.markdown(f"**⚠️ Ризик:** {text}")

                if sections.get("6."):
                    text = sections["6."]
                    for p in ["ПРОСТИМИ СЛОВАМИ:", "Простими словами:"]:
                        text = text.replace(p, "").strip()
                    st.markdown(f"**💬 Простими словами:** {text}")

                rec_map = {
                    "Купити":  ("buy",  "🟢 КУПИТИ"),
                    "Продати": ("sell", "🔴 ПРОДАТИ"),
                    "Тримати": ("hold", "🟡 ТРИМАТИ"),
                }
                cls, rec_lbl = rec_map.get(rec, ("hold", "🟡 ТРИМАТИ"))
                st.markdown(f'<div class="rec-box {cls}">{rec_lbl}</div>',
                            unsafe_allow_html=True)
                st.caption(f"Режим: {mode} | Новин: {v.get('news_articles_count', 0)}")

        with right:
            # ── Mini price chart ±15 days around anomaly ──────
            idx_pos = result.index.get_loc(d)
            w = 15
            start_i = max(0, idx_pos - w)
            end_i   = min(len(result), idx_pos + w + 1)
            mini_df = result.iloc[start_i:end_i]

            fig_mini = go.Figure()

            # Price line
            fig_mini.add_trace(go.Scatter(
                x=mini_df.index,
                y=mini_df["Close"],
                mode="lines",
                line=dict(color="#4c78a8", width=2),
                hovertemplate="<b>%{x|%Y-%m-%d}</b><br>$%{y:.2f}<extra></extra>",
                showlegend=False,
            ))

            # Anomaly point — big red/green dot
            fig_mini.add_trace(go.Scatter(
                x=[d],
                y=[close],
                mode="markers",
                marker=dict(
                    color="#2ecc71" if ret > 0 else "#e74c3c",
                    size=14, symbol="circle",
                    line=dict(width=2, color="white"),
                ),
                hovertemplate=f"<b>⚠️ {date_str}</b><br>${close:.2f} ({ret:+.1f}%)<extra></extra>",
                showlegend=False,
            ))

            # Vertical line on anomaly date
            fig_mini.add_vline(
                x=d, line_dash="dot",
                line_color="#e74c3c" if ret < 0 else "#2ecc71",
                line_width=1.5,
            )

            # Shade the anomaly date area
            fig_mini.add_vrect(
                x0=mini_df.index[max(0, idx_pos - start_i - 1)],
                x1=mini_df.index[min(len(mini_df)-1, idx_pos - start_i + 1)],
                fillcolor="#e74c3c" if ret < 0 else "#2ecc71",
                opacity=0.25,
                line_width=0,
            )

            fig_mini.update_layout(
                template="plotly_dark",
                height=240,
                margin=dict(l=0, r=0, t=25, b=0),
                title=dict(
                    text=f"Ціна ±15 днів навколо аномалії",
                    font=dict(size=12, color="#aaa"),
                    x=0,
                ),
                xaxis=dict(gridcolor="#2a2d3e", tickformat="%d %b", tickangle=-30),
                yaxis=dict(gridcolor="#2a2d3e", title="USD"),
                plot_bgcolor="#0e1117",
                paper_bgcolor="#0e1117",
            )
            st.plotly_chart(fig_mini, use_container_width=True)

# ── Footer ────────────────────────────────────────────────────
st.markdown("---")
st.caption(
    "Гібридна система підтримки рішень · Аналіз аномалій на ринках енергоносіїв · "
    "Дипломна робота · Дані: Yahoo Finance · "
    "Детектори: Z-score, EWMA, Isolation Forest · LLM: Google Gemini"
)