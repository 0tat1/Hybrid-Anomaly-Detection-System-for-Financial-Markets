"""
Visualization module - comprehensive charts for all thesis sections
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyArrowPatch
import seaborn as sns
from statsmodels.graphics.tsaplots import plot_acf
from scipy import stats
import warnings
warnings.filterwarnings("ignore")

# Style settings
plt.rcParams.update({
    "figure.dpi": 150,
    "font.family": "DejaVu Sans",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "axes.labelsize": 11,
    "axes.titlesize": 13,
    "legend.fontsize": 9,
})

COLORS = {
    "primary": "#1F4E79",
    "secondary": "#2E86AB",
    "accent": "#E84855",
    "warning": "#F4A261",
    "success": "#2A9D8F",
    "gray": "#6C757D",
    "light": "#E9ECEF",
    "BZ=F": "#1F4E79",
    "HO=F": "#2A9D8F",
    "RB=F": "#E84855",
    "purple": "#7d3c98",
}

from pathlib import Path


def save_fig(name: str):
    base_path = Path(__file__).parent.resolve()
    target_dir = base_path / "outputs" / "figures"

    if target_dir.exists() and not target_dir.is_dir():
        target_dir.unlink()

    try:
        target_dir.mkdir(parents=True, exist_ok=True)
    except (FileExistsError, Exception):
        pass

    file_path = target_dir / f"{name}.png"

    try:
        plt.savefig(str(file_path), bbox_inches="tight", dpi=150)
        plt.close()
        print(f"--- Saved: {file_path.name}")
    except Exception as e:
        print(f"!!! Error saving {name}: {e}")
        try:
            fallback = base_path / f"FALLBACK_{name}.png"
            plt.savefig(str(fallback))
            plt.close()
        except:
            pass


def plot_time_series_decomposition(df: pd.DataFrame, ticker: str):
    """Decomposition: trend + seasonality + residual"""
    from statsmodels.tsa.seasonal import seasonal_decompose

    series = df["Close"].resample("W").mean().dropna()
    if len(series) < 52:
        print(f"Not enough data for decomposition: {ticker}")
        return

    result = seasonal_decompose(series, model="additive", period=52)

    fig, axes = plt.subplots(4, 1, figsize=(14, 10))
    fig.suptitle(f"Декомпозиція часового ряду — {ticker}", fontsize=14, fontweight="bold")

    result.observed.plot(ax=axes[0], color=COLORS["primary"])
    axes[0].set_ylabel("Спостережуваний ряд")

    result.trend.plot(ax=axes[1], color=COLORS["secondary"])
    axes[1].set_ylabel("Тренд")

    result.seasonal.plot(ax=axes[2], color=COLORS["success"])
    axes[2].set_ylabel("Сезонність")

    result.resid.plot(ax=axes[3], color=COLORS["accent"], alpha=0.7)
    axes[3].set_ylabel("Залишок")
    axes[3].set_xlabel("Дата")

    plt.tight_layout()
    save_fig(f"decomposition_{ticker.replace('=','_')}")


def plot_returns_distribution(data: dict):
    """Log-returns distribution vs normal"""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle("Розподіл лог-доходностей vs нормальний розподіл", fontsize=13, fontweight="bold")

    for ax, (ticker, df) in zip(axes, data.items()):
        returns = df["log_returns"].dropna()

        ax.hist(returns, bins=60, density=True, alpha=0.6,
                color=COLORS.get(ticker, COLORS["primary"]),
                label="Лог-доходності", edgecolor="white", linewidth=0.3)

        x = np.linspace(returns.min(), returns.max(), 200)
        normal_pdf = stats.norm.pdf(x, returns.mean(), returns.std())
        ax.plot(x, normal_pdf, color=COLORS["accent"], linewidth=2,
                label="Нормальний розподіл")

        ax.set_title(f"{ticker}")
        ax.set_xlabel("Лог-доходність")
        ax.set_ylabel("Щільність")
        ax.legend()

        kurt = returns.kurt()
        skew = returns.skew()
        ax.text(0.05, 0.95, f"Ексцес: {kurt:.2f}\nАсиметрія: {skew:.2f}",
                transform=ax.transAxes, va="top",
                bbox=dict(boxstyle="round", facecolor="white", alpha=0.8))

    plt.tight_layout()
    save_fig("returns_distribution")


def plot_acf_chart(data: dict):
    """Autocorrelation function for log-returns"""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle("Автокореляційна функція лог-доходностей", fontsize=13, fontweight="bold")

    for ax, (ticker, df) in zip(axes, data.items()):
        returns = df["log_returns"].dropna()
        plot_acf(returns, lags=30, ax=ax, color=COLORS.get(ticker, COLORS["primary"]),
                 title=f"ACF — {ticker}", zero=False)

    plt.tight_layout()
    save_fig("acf_charts")


def plot_volatility_clustering(data: dict):
    """Volatility clustering visualization"""
    fig, axes = plt.subplots(3, 1, figsize=(14, 10))
    fig.suptitle("Кластеризація волатильності на енергетичних ринках", fontsize=13, fontweight="bold")

    for ax, (ticker, df) in zip(axes, data.items()):
        returns = df["returns"].dropna()
        ax.plot(returns.index, returns.abs(), color=COLORS.get(ticker, COLORS["primary"]),
                alpha=0.7, linewidth=0.8, label="|Доходність|")
        ax.fill_between(returns.index, returns.abs(), alpha=0.3,
                        color=COLORS.get(ticker, COLORS["primary"]))
        ax.set_ylabel(f"{ticker}\n|Доходність|")
        ax.legend(loc="upper right")

        # Highlight COVID and Ukraine war periods
        ax.axvspan(pd.Timestamp("2020-02-01"), pd.Timestamp("2020-06-01"),
                   alpha=0.15, color="red", label="COVID-19")
        ax.axvspan(pd.Timestamp("2022-02-24"), pd.Timestamp("2022-06-01"),
                   alpha=0.15, color="orange", label="Вторгнення РФ")

    axes[0].legend(loc="upper right")
    axes[-1].set_xlabel("Дата")
    plt.tight_layout()
    save_fig("volatility_clustering")



def plot_price_with_anomalies(df: pd.DataFrame, anomalies: pd.DataFrame, ticker: str):
    """Price series with consensus anomalies highlighted"""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
    fig.suptitle(f"Цінова динаміка та виявлені аномалії — {ticker}", fontsize=13, fontweight="bold")

    # Price
    ax1.plot(df.index, df["Close"], color=COLORS["primary"], linewidth=1, label="Ціна закриття")
    if len(anomalies) > 0:
        for date in anomalies.index:
            if date in df.index:
                ax1.axvline(date, color=COLORS["accent"], alpha=0.4, linewidth=1.5)
        ax1.scatter(anomalies.index, df.loc[anomalies.index, "Close"],
                    color=COLORS["accent"], s=60, zorder=5, label=f"Аномалія (n={len(anomalies)})")
    ax1.set_ylabel("Ціна (USD)")
    ax1.legend()

    # Returns
    ax2.bar(df.index, df["returns"], color=np.where(df["returns"] >= 0,
            COLORS["success"], COLORS["accent"]), alpha=0.6, width=1.5, label="Доходність")
    ax2.axhline(0, color="black", linewidth=0.8)
    ax2.set_ylabel("Денна доходність")
    ax2.set_xlabel("Дата")
    ax2.legend()

    plt.tight_layout()
    save_fig(f"price_anomalies_{ticker.replace('=','_')}")


def plot_zscore_signal(df: pd.DataFrame, ticker: str, threshold: float = 3.0):
    """Z-score dynamics with threshold lines"""
    if "zscore" not in df.columns:
        return

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
    fig.suptitle(f"Z-score детектор — {ticker}", fontsize=13, fontweight="bold")

    ax1.plot(df.index, df["Close"], color=COLORS["primary"], linewidth=1)
    ax1.set_ylabel("Ціна (USD)")

    ax2.plot(df.index, df["zscore"], color=COLORS["secondary"], linewidth=1, alpha=0.8, label="Z-score")
    ax2.axhline(threshold, color=COLORS["accent"], linestyle="--", linewidth=1.5, label=f"+{threshold}σ")
    ax2.axhline(-threshold, color=COLORS["accent"], linestyle="--", linewidth=1.5, label=f"-{threshold}σ")
    ax2.axhline(0, color="gray", linewidth=0.8)

    anomaly_mask = df["zscore_anomaly"] == 1 if "zscore_anomaly" in df.columns else pd.Series(False, index=df.index)
    ax2.scatter(df.index[anomaly_mask], df.loc[anomaly_mask, "zscore"],
                color=COLORS["accent"], s=50, zorder=5, label="Аномалія")
    ax2.fill_between(df.index, df["zscore"], threshold,
                     where=df["zscore"] > threshold, alpha=0.3, color=COLORS["accent"])
    ax2.fill_between(df.index, df["zscore"], -threshold,
                     where=df["zscore"] < -threshold, alpha=0.3, color=COLORS["accent"])

    ax2.set_ylabel("Z-score")
    ax2.set_xlabel("Дата")
    ax2.legend()

    plt.tight_layout()
    save_fig(f"zscore_{ticker.replace('=','_')}")


def plot_ewma_signal(df: pd.DataFrame, ticker: str):
    """EWMA mean and volatility band"""
    if "ewma_mean" not in df.columns:
        return

    fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)
    fig.suptitle(f"EWMA детектор — {ticker}", fontsize=13, fontweight="bold")

    # Price + EWMA band
    axes[0].plot(df.index, df["Close"], color=COLORS["primary"], linewidth=1, label="Ціна")
    axes[0].set_ylabel("Ціна (USD)")
    axes[0].legend()

    # Returns + EWMA mean
    axes[1].plot(df.index, df["returns"], color=COLORS["gray"], alpha=0.5, linewidth=0.8, label="Доходність")
    if "ewma_mean" in df.columns:
        axes[1].plot(df.index, df["ewma_mean"], color=COLORS["secondary"], linewidth=1.5, label="EWMA середнє")
    if "ewma_std" in df.columns:
        upper = df["ewma_mean"] + 2.5 * df["ewma_std"]
        lower = df["ewma_mean"] - 2.5 * df["ewma_std"]
        axes[1].fill_between(df.index, lower, upper, alpha=0.2, color=COLORS["secondary"], label="±2.5σ коридор")
    axes[1].set_ylabel("Доходність")
    axes[1].legend()

    # EWMA z-score
    if "ewma_zscore" in df.columns:
        axes[2].plot(df.index, df["ewma_zscore"], color=COLORS["warning"], linewidth=1, label="EWMA Z-score")
        axes[2].axhline(2.5, color=COLORS["accent"], linestyle="--", linewidth=1.5)
        axes[2].axhline(-2.5, color=COLORS["accent"], linestyle="--", linewidth=1.5)
        axes[2].set_ylabel("EWMA Z-score")
        axes[2].legend()

    axes[-1].set_xlabel("Дата")
    plt.tight_layout()
    save_fig(f"ewma_{ticker.replace('=','_')}")


def plot_detector_comparison(result: pd.DataFrame, ticker: str):
    """All detector signals on one chart"""
    fig, axes = plt.subplots(4, 1, figsize=(14, 12), sharex=True)
    fig.suptitle(f"Порівняння сигналів детекторів — {ticker}", fontsize=13, fontweight="bold")

    # Price
    axes[0].plot(result.index, result["Close"], color=COLORS["primary"], linewidth=1)
    axes[0].set_ylabel("Ціна (USD)")

    detector_info = [
        ("zscore_anomaly", "Z-score", COLORS["secondary"]),
        ("ewma_anomaly", "EWMA", COLORS["success"]),
        ("if_anomaly", "Isolation Forest", COLORS["warning"]),
    ]

    for ax, (col, name, color) in zip(axes[1:], detector_info):
        if col in result.columns:
            anomaly_dates = result[result[col] == 1].index
            ax.bar(result.index, result[col], color=color, alpha=0.7, width=2, label=name)
            ax.set_ylabel(name)
            ax.set_ylim(-0.1, 1.5)
            ax.legend(loc="upper right")

    # Consensus
    if "consensus_anomaly" in result.columns:
        consensus_dates = result[result["consensus_anomaly"] == 1].index
        for date in consensus_dates:
            for ax in axes:
                ax.axvline(date, color=COLORS["accent"], alpha=0.3, linewidth=1)

    axes[-1].set_xlabel("Дата")
    plt.tight_layout()
    save_fig(f"detector_comparison_{ticker.replace('=','_')}")


def plot_anomaly_heatmap(data: dict, results: dict):
    """Heatmap of anomalies by year and month"""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle("Теплова карта аномалій за місяцями та роками", fontsize=13, fontweight="bold")

    for ax, (ticker, result) in zip(axes, results.items()):
        if "consensus_anomaly" not in result.columns:
            continue

        anomalies = result[result["consensus_anomaly"] == 1].copy()
        anomalies.index = anomalies.index.tz_localize(None)
        anomalies["year"] = anomalies.index.year
        anomalies["month"] = anomalies.index.month

        pivot = anomalies.groupby(["year", "month"]).size().unstack(fill_value=0)

        month_names = ["Січ", "Лют", "Бер", "Кві", "Тра", "Чер",
                       "Лип", "Сер", "Вер", "Жов", "Лис", "Гру"]
        pivot.columns = [month_names[m-1] for m in pivot.columns]

        sns.heatmap(pivot, ax=ax, cmap="YlOrRd", annot=True, fmt="d",
                    linewidths=0.5, cbar_kws={"label": "Кількість аномалій"})
        ax.set_title(f"{ticker}")
        ax.set_xlabel("Місяць")
        ax.set_ylabel("Рік")

    plt.tight_layout()
    save_fig("anomaly_heatmap")


def plot_arima_forecast(df: pd.DataFrame, fitted_model, ticker: str, n_plot: int = 200):
    """ARIMA fitted values vs actual + residuals"""
    if fitted_model is None or "arima_residual" not in df.columns:
        return

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
    fig.suptitle(f"ARIMA модель — {ticker}", fontsize=13, fontweight="bold")

    actual = df["log_returns"].dropna().iloc[-n_plot:]
    fitted = actual - df["arima_residual"].dropna().iloc[-n_plot:]

    ax1.plot(actual.index, actual, color=COLORS["primary"], linewidth=1,
             alpha=0.8, label="Фактичні лог-доходності")
    ax1.plot(fitted.index, fitted, color=COLORS["accent"], linewidth=1.2,
             linestyle="--", label="Підігнані значення ARIMA")
    ax1.set_ylabel("Лог-доходність")
    ax1.legend()

    residuals = df["arima_residual"].dropna().iloc[-n_plot:]
    ax2.bar(residuals.index, residuals, color=np.where(
        residuals >= 0, COLORS["success"], COLORS["accent"]),
        alpha=0.6, width=2, label="Залишки")
    ax2.axhline(0, color="black", linewidth=0.8)

    std3 = 3 * residuals.std()
    ax2.axhline(std3, color=COLORS["warning"], linestyle="--", linewidth=1.2, label="+3σ")
    ax2.axhline(-std3, color=COLORS["warning"], linestyle="--", linewidth=1.2, label="-3σ")
    ax2.set_ylabel("Залишок")
    ax2.set_xlabel("Дата")
    ax2.legend()

    plt.tight_layout()
    save_fig(f"arima_{ticker.replace('=','_')}")


def plot_correlation_matrix(data: dict):
    """Correlation matrix of returns across energy assets (UAH=X excluded — it's FX, not energy)"""
    energy_tickers = [t for t in data if t != "UAH=X"]

    series = {}
    for ticker in energy_tickers:
        df = data[ticker]
        idx = df.index.tz_localize(None) if df.index.tz is not None else df.index
        series[ticker] = pd.Series(df["returns"].values, index=idx)

    returns_df = pd.DataFrame(series)
    # pairwise=True uses available data per pair, avoiding full-row dropna
    corr = returns_df.corr(min_periods=200)

    n = len(corr)
    fig, ax = plt.subplots(figsize=(n + 3, n + 2))
    fig.suptitle("Матриця кореляції доходностей енергетичних активів",
                 fontsize=13, fontweight="bold")

    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    sns.heatmap(corr, ax=ax, mask=mask, annot=True, fmt=".3f", cmap="coolwarm",
                vmin=-1, vmax=1, square=False, linewidths=0.5,
                annot_kws={"size": 12},
                cbar_kws={"label": "Коефіцієнт кореляції Пірсона"})

    ax.set_title("")
    plt.tight_layout()
    save_fig("correlation_matrix")


def plot_metrics_comparison(metrics_data: list):
    """Bar chart comparing detector metrics including CUSUM"""
    if not metrics_data:
        return

    from evaluation import compare_detectors
    from src.preprocessing import preprocess_all
    from src.config import ASSETS
    from fusion import run_fusion_pipeline
    from sentiment_analyzer import build_sentiment_series
    from detectors.cusum import detect_anomalies_cusum

    # Build CUSUM row manually and append
    data = preprocess_all(ASSETS)
    df_rbf = data.get("RB=F")
    if df_rbf is not None:
        result, anomalies = run_fusion_pipeline(df_rbf)
        df_metrics = pd.DataFrame(metrics_data)

        if "cusum_anomaly" in result.columns:
            cusum_fired     = int(result["cusum_anomaly"].sum())
            cusum_consensus = int(result.loc[
                result.index.isin(anomalies.index), "cusum_anomaly"
            ].sum()) if not anomalies.empty else 0

            if cusum_fired > 0 and cusum_consensus > 0:
                p = cusum_consensus / cusum_fired
                r = cusum_consensus / len(anomalies) if len(anomalies) > 0 else 0
                f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0
                cusum_row = pd.DataFrame([{
                    "detector": "CUSUM",
                    "precision": round(p, 4),
                    "recall":    round(r, 4),
                    "f1_score":  round(f1, 4),
                }])
                df_metrics = pd.concat([df_metrics, cusum_row], ignore_index=True)
    else:
        df_metrics = pd.DataFrame(metrics_data)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle("Порівняння метрик якості детекторів (RB=F)",
                 fontsize=13, fontweight="bold")

    bar_colors = [
        COLORS["secondary"],
        COLORS["success"],
        COLORS["warning"],
        COLORS.get("purple", "#7d3c98"),
    ]

    for ax, metric in zip(axes, ["precision", "recall", "f1_score"]):
        if metric not in df_metrics.columns:
            continue
        colors = bar_colors[:len(df_metrics)]
        bars = ax.bar(
            df_metrics["detector"], df_metrics[metric],
            color=colors, alpha=0.85,
            edgecolor="white", linewidth=0.5,
        )
        ax.set_ylim(0, 1.15)
        ax.set_ylabel(metric.replace("_", " ").title())
        ax.set_title(metric.replace("_", " ").title())
        ax.tick_params(axis="x", rotation=15)
        for bar, val in zip(bars, df_metrics[metric]):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                val + 0.02,
                f"{val:.3f}",
                ha="center", va="bottom",
                fontsize=9, fontweight="bold",
            )

    plt.tight_layout()
    save_fig("metrics_comparison")


def plot_fva_parameters():
    """Parameter characteristic curves for FVA section"""
    params = {
        "X1 — Час виявлення аномалії (сек)": {
            "values": [15, 7, 2],
            "direction": "desc",
            "color": COLORS["primary"]
        },
        "X2 — Обсяг оперативної пам'яті (МБ)": {
            "values": [2048, 1024, 512],
            "direction": "desc",
            "color": COLORS["secondary"]
        },
        "X3 — Хибні спрацювання (од./1000)": {
            "values": [50, 25, 10],
            "direction": "desc",
            "color": COLORS["success"]
        },
        "X4 — Обсяг програмного коду (рядки)": {
            "values": [4000, 2500, 1000],
            "direction": "desc",
            "color": COLORS["warning"]
        },
    }

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.suptitle("Характеристики параметрів системи (ФВА)", fontsize=13, fontweight="bold")
    axes = axes.flatten()

    labels = ["Гірший", "Середній", "Кращий"]
    x = [0, 1, 2]

    for ax, (title, info) in zip(axes, params.items()):
        ax.plot(x, info["values"], color=info["color"], linewidth=2.5,
                marker="o", markersize=8, markerfacecolor="white",
                markeredgewidth=2.5, markeredgecolor=info["color"])
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_title(title, fontsize=10)
        ax.set_ylabel("Значення")

        for xi, yi in zip(x, info["values"]):
            ax.annotate(str(yi), (xi, yi), textcoords="offset points",
                       xytext=(0, 10), ha="center", fontsize=10, fontweight="bold")

    plt.tight_layout()
    save_fig("fva_parameters")



def plot_system_architecture():
    """Block diagram of the hybrid anomaly detection system"""
    fig, ax = plt.subplots(figsize=(16, 10))
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 10)
    ax.axis("off")
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    def draw_box(ax, x, y, w, h, text, color, fontsize=9, text_color="white"):
        box = plt.Rectangle((x, y), w, h, linewidth=1.5,
                            edgecolor="white", facecolor=color, zorder=3)
        ax.add_patch(box)
        ax.text(x + w/2, y + h/2, text, ha="center", va="center",
               fontsize=fontsize, color=text_color, fontweight="bold",
               zorder=4, wrap=True, multialignment="center")

    def draw_arrow(ax, x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                   arrowprops=dict(arrowstyle="->", color=COLORS["gray"],
                                  lw=2.0, connectionstyle="arc3,rad=0"))

    ax.set_title("Архітектура гібридної системи підтримки прийняття рішень",
                fontsize=14, fontweight="bold", pad=20)

    # Layer 1: Data sources
    draw_box(ax, 0.3, 8.2, 3.5, 1.2, "Джерела даних\nYahoo Finance API\n(BZ=F, HO=F, RB=F)",
             COLORS["primary"])
    draw_box(ax, 4.2, 8.2, 3.5, 1.2, "Новинні джерела\nNews API\n(фільтрація за датою)",
             COLORS["primary"])

    # Layer 2: Preprocessing
    draw_box(ax, 0.3, 6.5, 7.4, 1.2,
             "Попередня обробка даних\n(очищення, нормалізація, формування ознак)",
             COLORS["secondary"])

    # Layer 3: Detectors
    draw_box(ax, 0.3, 4.8, 1.6, 1.2, "Z-score\nW=30, τ=3.0", COLORS["success"], fontsize=8)
    draw_box(ax, 2.1, 4.8, 1.6, 1.2, "EWMA\nα=0.1, τ=2.5", COLORS["success"], fontsize=8)
    draw_box(ax, 3.9, 4.8, 1.8, 1.2, "CUSUM /\nPage-Hinkley", COLORS["success"], fontsize=8)
    draw_box(ax, 5.9, 4.8, 1.8, 1.2, "Isolation\nForest 5%", COLORS["success"], fontsize=8)

    # ARIMA box
    draw_box(ax, 8.5, 6.5, 3.0, 1.2, "ARIMA(1,1,1)\nПрогнозування\nлог-доходностей",
             COLORS["warning"])

    # Layer 4: Fusion
    draw_box(ax, 0.3, 3.0, 7.4, 1.3,
             "Модуль агрегації (Fusion)\nПравило консенсусу: аномалія якщо ≥ 2/4 детекторів погоджуються",
             COLORS["primary"])

    # Layer 5: LLM
    draw_box(ax, 8.5, 4.8, 3.0, 1.2, "Векторна БД\nFAISS\n(ембедінги новин)", COLORS["secondary"])
    draw_box(ax, 8.5, 3.0, 3.0, 1.3, "LLM Верифікатор\nRAG-архітектура\nGPT / Claude API",
             COLORS["accent"])

    # Layer 6: Output
    draw_box(ax, 0.3, 1.2, 11.2, 1.3,
             "Результат: Аномалія підтверджена / відхилена + Текстове пояснення для аналітика",
             COLORS["primary"])

    # Arrows - data flow
    draw_arrow(ax, 2.05, 8.2, 2.05, 7.7)
    draw_arrow(ax, 5.95, 8.2, 5.95, 7.7)
    draw_arrow(ax, 4.0, 6.5, 4.0, 6.0)

    # Arrows to detectors
    for x_center in [1.1, 2.9, 4.8, 6.8]:
        draw_arrow(ax, x_center, 6.5, x_center, 6.0)

    # Arrows to fusion
    for x_center in [1.1, 2.9, 4.8, 6.8]:
        draw_arrow(ax, x_center, 4.8, x_center, 4.3)

    draw_arrow(ax, 4.0, 3.0, 4.0, 2.5)

    # ARIMA arrows
    draw_arrow(ax, 10.0, 6.5, 10.0, 6.0)
    draw_arrow(ax, 10.0, 4.8, 10.0, 4.3)
    draw_arrow(ax, 10.0, 3.0, 10.0, 2.5)

    # LLM arrows
    draw_arrow(ax, 5.95, 8.2, 10.0, 7.7)

    # Final output
    draw_arrow(ax, 5.95, 3.0, 5.95, 2.5)

    # Labels for layers
    layer_labels = [
        (12.5, 8.8, "Шар 1\nДані"),
        (12.5, 7.1, "Шар 2\nОбробка"),
        (12.5, 5.4, "Шар 3\nДетекція"),
        (12.5, 3.65, "Шар 4\nАгрегація"),
        (12.5, 1.85, "Шар 5\nРезультат"),
    ]
    for x, y, label in layer_labels:
        ax.text(x, y, label, ha="center", va="center", fontsize=9,
               color=COLORS["gray"], style="italic")

    plt.tight_layout()
    save_fig("system_architecture")



def generate_all_charts(data: dict, results: dict, arima_results: dict = None):
    """
    Generates all charts for the thesis

    Args:
        data: Dict {ticker: preprocessed DataFrame}
        results: Dict {ticker: (full_result_df, anomalies_df)}
        arima_results: Dict {ticker: (result_df, forecast, summary, fitted_model)}
    """
    print("\n" + "="*50)
    print("GENERATING ALL CHARTS")
    print("="*50)

    # Section 2: Theory
    print("\n[Section 2] Theoretical charts...")
    for ticker, df in data.items():
        plot_time_series_decomposition(df, ticker)
        plot_zscore_signal(results[ticker][0], ticker)
        plot_ewma_signal(results[ticker][0], ticker)

    plot_returns_distribution(data)
    plot_acf_chart(data)
    plot_volatility_clustering(data)

    # Section 3: Results
    print("\n[Section 3] Results charts...")
    for ticker, (result, anomalies) in results.items():
        plot_price_with_anomalies(data[ticker], anomalies, ticker)
        plot_detector_comparison(result, ticker)

    plot_anomaly_heatmap(data, {t: r[0] for t, r in results.items()})
    plot_correlation_matrix(data)

    # ARIMA charts
    if arima_results:
        for ticker, (result, forecast, summary, fitted) in arima_results.items():
            plot_arima_forecast(result, fitted, ticker)

    # Metrics comparison (use RB=F as best example)
    rbf_result = results.get("RB=F", (None, None))[0]
    if rbf_result is not None:
        from evaluation import compare_detectors
        metrics_df = compare_detectors(rbf_result)
        if not metrics_df.empty:
            plot_metrics_comparison(metrics_df.to_dict("records"))

    # Section 4: FVA
    print("\n[Section 4] FVA charts...")
    plot_fva_parameters()

    # Architecture diagram
    print("\n[Architecture] System diagram...")
    plot_system_architecture()

    print(f"\nAll charts saved to: outputs/figures/")


if __name__ == "__main__":
    from src.preprocessing import preprocess_all
    from src.config import ASSETS
    from fusion import run_fusion_pipeline
    from models.arima import run_arima_pipeline
    from sentiment_analyzer import build_sentiment_series

    print("Loading data...")
    data = preprocess_all(ASSETS)

    print("Running detectors...")
    results = {}
    arima_results = {}
    for ticker, df in data.items():
        result, anomalies = run_fusion_pipeline(df)
        results[ticker] = (result, anomalies)
        sentiment = build_sentiment_series(ticker, df.index, use_gdelt=False)
        arima_result, forecast, summary = run_arima_pipeline(df, ticker=ticker, exog=sentiment)
        arima_results[ticker] = (result, forecast, summary, arima_result)

    generate_all_charts(data, results, arima_results)