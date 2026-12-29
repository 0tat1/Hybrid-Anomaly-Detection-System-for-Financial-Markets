"""
LLM Verifier — contextual verification using Google Gemini API
Gemini безкоштовний tier: 1500 запитів/день, без картки
"""

import pandas as pd
import logging
from typing import Optional
from src.config import GEMINI_API_KEY, LLM_MODEL
from news_retrieval import fetch_news, format_news_context

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

TICKER_NAMES = {
    "BZ=F": "Нафта Brent",
    "HO=F": "Дизельне паливо (Heating Oil)",
    "RB=F": "Бензин (RBOB Gasoline)",
}


def build_verification_prompt(ticker: str, date: pd.Timestamp,
                               anomaly_info: dict, news_context: str) -> str:
    date_str = str(date)[:10]
    asset_name = TICKER_NAMES.get(ticker, ticker)
    ret = anomaly_info.get("return", 0)
    ret_str = f"{ret*100:.2f}%" if isinstance(ret, float) else str(ret)
    direction = "зростання" if isinstance(ret, float) and ret > 0 else "падіння"
    zscore = anomaly_info.get("zscore", "N/A")
    zscore_str = f"{zscore:.2f}" if isinstance(zscore, float) else str(zscore)
    detectors = anomaly_info.get("detectors_count", 0)

    return f"""Ви — досвідчений фінансовий аналітик ринків енергоносіїв. 
Проаналізуйте виявлену аномалію та надайте ЗРОЗУМІЛУ відповідь ПРОСТОЮ МОВОЮ для менеджера без технічної освіти.

═══ ВИЯВЛЕНА АНОМАЛІЯ ═══
• Актив: {asset_name}
• Дата: {date_str}
• Зміна ціни за день: {ret_str} ({direction})
• Статистичне відхилення (Z-score): {zscore_str} стандартних відхилень від норми
• Підтверджено {detectors} з 3 детекторів аномалій

═══ КОНТЕКСТ З НОВИН ═══
{news_context}

═══ ЗАВДАННЯ ═══
Дайте відповідь у ТОЧНО ТАКОМУ форматі (без відхилень):

1. ПІДТВЕРДЖЕННЯ: [Так / Частково / Ні] — чи пояснюють новини цю зміну ціни?

2. ПРИЧИНА: [1-2 речення простою мовою — що саме сталось і чому ціна змінилась]

3. КАТЕГОРІЯ: [одне з: Геополітика | Попит/Пропозиція | Економіка | Технічний збій | Сезонність | Інше]

4. РИЗИК ДЛЯ БІЗНЕСУ: [Низький / Середній / Високий] — як це може вплинути на закупівлі палива?

5. РЕКОМЕНДАЦІЯ: [Купити зараз / Зачекати / Продати запаси] — та чому (1 речення)

6. ПРОСТИМИ СЛОВАМИ: [2-3 речення — поясніть ситуацію так, ніби розповідаєте колезі за обідом]"""


def call_gemini_api(prompt: str) -> Optional[str]:
    try:
        import google.generativeai as genai
        genai.configure(api_key=GEMINI_API_KEY)
        model = genai.GenerativeModel(
            model_name=LLM_MODEL,
            system_instruction=(
                "Ви досвідчений фінансовий аналітик енергетичних ринків. "
                "Відповідайте ТІЛЬКИ українською мовою. "
                "Будьте конкретними та зрозумілими для нефінансистів. "
                "Суворо дотримуйтесь заданого формату відповіді."
            ),
        )
        response = model.generate_content(
            prompt,
            generation_config={"max_output_tokens": 700, "temperature": 0.2},
        )
        return response.text
    except ImportError:
        logger.warning("google-generativeai not installed: pip install google-generativeai")
        return None
    except Exception as e:
        logger.error(f"Gemini API error: {e}")
        return None


def mock_llm_response(ticker: str, date: pd.Timestamp, anomaly_info: dict) -> str:
    date_str = str(date)[:10]
    ret = anomaly_info.get("return", 0)
    asset = TICKER_NAMES.get(ticker, ticker)

    known = {
        "2021-11-26": (
            "Так",
            "З'явився новий штам COVID-19 Омікрон. Країни одразу закрили кордони та заборонили польоти з Африки, що викликало паніку на ринках.",
            "Макроекономіка",
            "Середній",
            "Зачекати",
            f"Уявіть: весь світ злякався нового вірусу і перестав літати та подорожувати — попит на паливо одразу впав. {asset} подешевшав на 12% за один день. Варто почекати кілька днів, поки ринки заспокояться.",
        ),
        "2022-03-09": (
            "Так",
            "З'явились чутки про можливі мирні переговори між Росією та Україною. Трейдери, які купили нафту на піку, почали фіксувати прибуток.",
            "Геополітика",
            "Високий",
            "Зачекати",
            f"Після різкого зростання через війну в Україні ринок трохи охолов на чутках про переговори. Але ситуація залишається дуже невизначеною — ціни можуть знову підскочити будь-якої миті.",
        ),
        "2022-03-01": (
            "Так",
            "Захід запровадив масштабні санкції проти Росії — найбільшого виробника нафти. Ринки злякались перебоїв у постачанні.",
            "Геополітика",
            "Високий",
            "Купити зараз",
            f"Через санкції проти Росії ринок побоюється, що нафти та дизелю може не вистачати. {asset} подорожчав на 10%. Якщо маєте можливість — варто поповнити запаси зараз, поки ціни можуть іще вирости.",
        ),
        "2020-03-09": (
            "Так",
            "Росія та Саудівська Аравія розпочали цінову війну, одночасно пандемія COVID-19 знищила попит на паливо.",
            "Попит/Пропозиція",
            "Високий",
            "Зачекати",
            f"Двічі вдарило одночасно: величезна кількість нафти залила ринок (цінова війна), і ніхто не їздить та не літає (COVID). {asset} обвалився на 30%. Найкраще зачекати — невідомо, де буде дно.",
        ),
        "2025-04-03": (
            "Так",
            "OPEC+ несподівано різко збільшила видобуток нафти, а Трамп запровадив нові тарифи — разом це вдарило по цінах.",
            "Попит/Пропозиція",
            "Середній",
            "Зачекати",
            f"Нафти стало більше ніж очікувалось (OPEC збільшила видобуток), а тарифи Трампа загрожують уповільненням світової економіки. {asset} подешевшав. Варто зачекати — ситуація нестабільна.",
        ),
        "2022-08-01": (
            "Так",
            "Економічні дані вказують на уповільнення світової економіки, що знижує попит на паливо.",
            "Економіка",
            "Середній",
            "Зачекати",
            f"Економіка сповільнюється — менше виробництва означає менше потреби в пальному. {asset} впав на {abs(ret)*100:.1f}%. Немає сенсу поспішати з покупкою.",
        ),
    }

    direction = "зріс" if ret > 0 else "впав"
    default = (
        "Частково",
        f"Ціна змінилась через загальну невизначеність на енергетичних ринках.",
        "Інше",
        "Середній",
        "Зачекати",
        f"{asset} {direction} на {abs(ret)*100:.1f}% {date_str}. Причина не є очевидною з доступних даних. Рекомендуємо слідкувати за новинами перед прийняттям рішення.",
    )

    confirmed, reason, category, risk, rec, plain = known.get(date_str, default)

    risk_emoji = {"Низький": "🟢", "Середній": "🟡", "Високий": "🔴"}.get(risk, "⚪")
    rec_emoji = {"Купити зараз": "🟢 КУПИТИ", "Зачекати": "🟡 ЗАЧЕКАТИ", "Продати запаси": "🔴 ПРОДАТИ"}.get(rec, "🟡 ЗАЧЕКАТИ")

    return (
        f"1. ПІДТВЕРДЖЕННЯ: {confirmed}\n\n"
        f"2. ПРИЧИНА: {reason}\n\n"
        f"3. КАТЕГОРІЯ: {category}\n\n"
        f"4. РИЗИК ДЛЯ БІЗНЕСУ: {risk_emoji} {risk}\n\n"
        f"5. РЕКОМЕНДАЦІЯ: {rec_emoji} — {reason.split('.')[0]}.\n\n"
        f"6. ПРОСТИМИ СЛОВАМИ: {plain}"
    )


def parse_recommendation(llm_response: str) -> str:
    if not llm_response:
        return "Зачекати"
    resp = llm_response.upper()
    if "КУПИТИ" in resp:
        return "Купити зараз"
    elif "ПРОДАТИ" in resp:
        return "Продати запаси"
    return "Зачекати"


def verify_anomaly(ticker: str, date: pd.Timestamp,
                   anomaly_info: dict, use_mock: bool = None) -> dict:
    logger.info(f"Verifying: {ticker} on {str(date)[:10]}")

    articles = fetch_news(ticker, date)
    news_context = format_news_context(articles)
    prompt = build_verification_prompt(ticker, date, anomaly_info, news_context)

    if use_mock is None:
        use_mock = not bool(GEMINI_API_KEY)

    llm_response = None
    mode = "mock"

    if not use_mock:
        llm_response = call_gemini_api(prompt)
        if llm_response:
            mode = "gemini-api"
        else:
            use_mock = True

    if use_mock or not llm_response:
        llm_response = mock_llm_response(ticker, date, anomaly_info)
        mode = "mock"

    return {
        "ticker": ticker,
        "date": str(date)[:10],
        "anomaly_info": anomaly_info,
        "news_articles_count": len(articles),
        "news_articles": articles,
        "llm_response": llm_response,
        "recommendation": parse_recommendation(llm_response),
        "verified": "Так" in (llm_response or ""),
        "mode": mode,
    }


def verify_all_anomalies(anomalies_df: pd.DataFrame,
                          ticker: str, result_df: pd.DataFrame) -> list:
    verifications = []
    for date, row in anomalies_df.iterrows():
        anomaly_info = {
            "return": row.get("returns", 0),
            "zscore": row.get("zscore", "N/A"),
            "ewma_zscore": row.get("ewma_zscore", "N/A"),
            "if_score": row.get("if_score", "N/A"),
            "detectors_count": int(row.get("detectors_count", 0)),
            "close": row.get("Close", "N/A"),
        }
        v = verify_anomaly(ticker, date, anomaly_info)
        verifications.append(v)
        logger.info(f"  {str(date)[:10]}: {'✓' if v['verified'] else '~'} | rec={v['recommendation']}")
    return verifications


def print_verification_report(verifications: list):
    print("\n" + "="*60)
    print("LLM ANOMALY VERIFICATION REPORT")
    print("="*60)
    for v in verifications:
        ret = v["anomaly_info"].get("return", 0)
        print(f"\n{'─'*50}")
        print(f"Asset: {v['ticker']} | Date: {v['date']} | Return: {ret*100:.2f}% | Mode: {v['mode']}")
        print(f"Recommendation: {v['recommendation']}")
        print(f"\n{v['llm_response']}")