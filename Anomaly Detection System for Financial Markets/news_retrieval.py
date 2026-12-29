"""
News retrieval module - comprehensive events database + NewsAPI fallback
"""

import requests
import pandas as pd
import logging
from datetime import timedelta, datetime
import os
NEWS_API_KEY = os.getenv("NEWS_API_KEY")

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────
# COMPREHENSIVE ENERGY MARKET EVENTS DATABASE
# ─────────────────────────────────────────────────────────────
ENERGY_EVENTS_DB = {
    # 2020: COVID-19 & Oil Price War
    "2020-01-20": {
        "title": "Перший підтверджений випадок COVID-19 поза Китаєм",
        "description": "США підтвердили перший випадок COVID-19. Початок глобального поширення пандемії викликав занепокоєння щодо падіння попиту на енергоносії.",
        "category": "Макроекономічний фактор", "impact": "negative",
    },
    "2020-03-06": {
        "title": "Провал переговорів OPEC+ — початок цінової війни",
        "description": "Росія відмовилась скорочувати видобуток нафти. Саудівська Аравія оголосила про різке збільшення видобутку та знижки. Початок цінової війни.",
        "category": "Зміна попиту/пропозиції", "impact": "negative",
    },
    "2020-03-09": {
        "title": "Обвал нафти на 30% — найбільший з 1991 року",
        "description": "Brent впав з $45 до $31 за барель. Цінова війна Саудівська Аравія–Росія поєднана з панікою COVID-19. Найбільше одноденне падіння за 30 років.",
        "category": "Зміна попиту/пропозиції", "impact": "negative",
    },
    "2020-03-11": {
        "title": "ВООЗ оголосила COVID-19 пандемією",
        "description": "Офіційне оголошення пандемії. Більшість країн розпочали введення локдаунів. Попит на паливо обвалився через зупинку транспорту.",
        "category": "Макроекономічний фактор", "impact": "negative",
    },
    "2020-03-16": {
        "title": "Глобальні локдауни — попит на паливо обвалився",
        "description": "США, ЄС та більшість країн ввели обмеження на пересування. Попит на авіапаливо впав на 70%, бензин — на 40-50%.",
        "category": "Макроекономічний фактор", "impact": "negative",
    },
    "2020-04-02": {
        "title": "OPEC+ скоротила видобуток на рекордні 9.7 млн б/д",
        "description": "Найбільше скорочення видобутку в історії OPEC. Угода між 23 країнами підтримала ринок.",
        "category": "Зміна попиту/пропозиції", "impact": "positive",
    },
    "2020-04-20": {
        "title": "WTI нафта вперше в історії стала від'ємною (-$37/бар)",
        "description": "Безпрецедентна подія: переповнення нафтосховищ в США. Ф'ючерси WTI впали до -$37 за барель.",
        "category": "Зміна попиту/пропозиції", "impact": "negative",
    },
    "2020-05-05": {
        "title": "OPEC+ підтвердила дотримання квот — ринки стабілізувались",
        "description": "Країни OPEC+ показали рекордний рівень дотримання угоди (>100%). Ринки позитивно відреагували.",
        "category": "Зміна попиту/пропозиції", "impact": "positive",
    },
    "2020-09-08": {
        "title": "OPEC знизила прогноз попиту — Brent впав нижче $40",
        "description": "Перегляд прогнозу відновлення попиту через другу хвилю COVID-19 в Європі. Brent впав нижче $40.",
        "category": "Зміна попиту/пропозиції", "impact": "negative",
    },
    "2020-11-09": {
        "title": "Pfizer: вакцина від COVID-19 ефективна на 90%",
        "description": "Перша позитивна новина про вакцину. Нафта злетіла на 8% за день на очікуванні відновлення попиту.",
        "category": "Макроекономічний фактор", "impact": "positive",
    },
    # 2021
    "2021-01-08": {
        "title": "Саудівська Аравія добровільно скоротила видобуток на 1 млн б/д",
        "description": "Несподіване рішення підтримати ринок. Ціни різко зросли.",
        "category": "Зміна попиту/пропозиції", "impact": "positive",
    },
    "2021-02-10": {
        "title": "Зимовий шторм Uri в США — зупинка НПЗ у Техасі",
        "description": "Катастрофічні морози зупинили видобуток і НПЗ. Виробництво впало на 4 млн б/д. Бензин та дизель різко подорожчали.",
        "category": "Технічний збій ринку", "impact": "positive",
    },
    "2021-03-18": {
        "title": "Зростання запасів нафти в США + призупинення вакцинації AstraZeneca",
        "description": "Запаси нафти в США несподівано зросли. Одночасно кілька країн ЄС призупинили вакцинацію AstraZeneca — побоювання уповільнення відновлення.",
        "category": "Зміна попиту/пропозиції", "impact": "negative",
    },
    "2021-07-06": {
        "title": "Розпад угоди OPEC+ — суперечка Саудівська Аравія vs ОАЕ",
        "description": "Переговори зайшли в глухий кут через суперечку щодо базових рівнів видобутку. Невизначеність спричинила волатильність.",
        "category": "Зміна попиту/пропозиції", "impact": "negative",
    },
    "2021-07-19": {
        "title": "Дельта-штам COVID-19 — нові обмеження в Азії",
        "description": "Стрімке поширення Дельта-штаму. Нові обмеження в Азії та побоювання щодо авіаперевезень. Нафта впала на 7% за день.",
        "category": "Макроекономічний фактор", "impact": "negative",
    },
    "2021-11-03": {
        "title": "ФРС оголосила початок скорочення QE — долар зміцнів",
        "description": "Федеральна резервна система оголосила початок tapering (скорочення купівлі активів). Зміцнення долара чинило тиск на ціни сировини.",
        "category": "Макроекономічний фактор", "impact": "negative",
    },
    "2021-11-26": {
        "title": "🚨 Омікрон: новий штам COVID-19 — глобальний обвал",
        "description": "Південна Африка повідомила про нову мутацію Омікрон (B.1.1.529). ВООЗ негайно оголосила його варіантом занепокоєння. Заборона польотів з Африки. Brent впав на 12%, дизель та бензин — на 11-13% за ОДИН день. Найбільший одноденний обвал з квітня 2020 року. Паніка на всіх ринках.",
        "category": "Макроекономічний фактор", "impact": "negative",
    },
    # 2022: Війна в Україні
    "2022-02-24": {
        "title": "🚨 Росія розпочала повномасштабне вторгнення в Україну",
        "description": "Збройні сили Росії атакували Україну. Росія — 10-11% світового видобутку нафти. Brent перевищив $100 вперше з 2014 року.",
        "category": "Геополітична подія", "impact": "positive",
    },
    "2022-03-01": {
        "title": "🚨 Захід запровадив масштабні санкції проти Росії",
        "description": "США, ЄС, Великобританія відключили Росію від SWIFT, заморозили активи. Brent перевищив $110. Ринки побоювались перебоїв постачання.",
        "category": "Геополітична подія", "impact": "positive",
    },
    "2022-03-02": {
        "title": "BP, Shell, ExxonMobil масово виходять з Росії",
        "description": "Найбільші нафтові компанії світу оголосили вихід з Росії. Загроза колапсу російського видобутку. Ціни продовжили зростання.",
        "category": "Геополітична подія", "impact": "positive",
    },
    "2022-03-08": {
        "title": "США заборонили імпорт російської нафти",
        "description": "Байден підписав указ про повну заборону. Brent торгувався вище $130 — максимум з 2008 року.",
        "category": "Геополітична подія", "impact": "positive",
    },
    "2022-03-09": {
        "title": "Чутки про переговори Росія-Україна — різке падіння",
        "description": "Повідомлення про можливі мирні переговори. Brent впав на 13%, дизель — на 22% за день. Трейдери фіксували прибуток після рекордного зростання.",
        "category": "Геополітична подія", "impact": "negative",
    },
    "2022-07-05": {
        "title": "Рецесійні страхи переважили геополітику",
        "description": "ФРС агресивно підвищує ставки. Побоювання рецесії — ринки переключились з геополітики на попит.",
        "category": "Макроекономічний фактор", "impact": "negative",
    },
    "2022-07-21": {
        "title": "ЄЦБ підвищив ставку вперше за 11 років",
        "description": "Перше підвищення ставки ЄЦБ з 2011 року. Рецесійні побоювання в Єврозоні посилились.",
        "category": "Макроекономічний фактор", "impact": "negative",
    },
    "2022-08-01": {
        "title": "PMI вказують на рецесію — нафта падає",
        "description": "Індекси ділової активності по всьому світу показали різке уповільнення. Побоювання рецесії та зниження попиту вдарили по цінах бензину та дизелю.",
        "category": "Макроекономічний фактор", "impact": "negative",
    },
    "2022-10-05": {
        "title": "OPEC+ оголосила рекордне скорочення на 2 млн б/д",
        "description": "Найбільше скорочення з пандемії 2020 року. Рішення викликало критику з боку США.",
        "category": "Зміна попиту/пропозиції", "impact": "positive",
    },
    # 2023
    "2023-01-09": {
        "title": "Китай відкрився після COVID — зростання попиту",
        "description": "Найбільший імпортер нафти скасував карантинні обмеження. Очікування різкого зростання попиту.",
        "category": "Зміна попиту/пропозиції", "impact": "positive",
    },
    "2023-03-10": {
        "title": "Silicon Valley Bank збанкрутував — банківська криза",
        "description": "Крах SVB та загроза банківської кризи. Побоювання рецесії вдарили по нафті.",
        "category": "Макроекономічний фактор", "impact": "negative",
    },
    "2023-04-02": {
        "title": "OPEC+ несподівано скоротила видобуток ще на 1.16 млн б/д",
        "description": "Несподіване рішення. Brent підскочив на 6% за день.",
        "category": "Зміна попиту/пропозиції", "impact": "positive",
    },
    "2023-10-07": {
        "title": "Атака ХАМАС на Ізраїль — геополітична напруга",
        "description": "Терористична атака спричинила побоювання розширення конфлікту на Близькому Сході.",
        "category": "Геополітична подія", "impact": "positive",
    },
    # 2024
    "2024-03-01": {
        "title": "Сильний попит в США та Азії — зростання нафти",
        "description": "Холодна зима 2023-2024 стимулювала попит на дизель та мазут. Позитивні дані по споживанню.",
        "category": "Зміна попиту/пропозиції", "impact": "positive",
    },
    "2024-04-01": {
        "title": "Атаки на нафтову інфраструктуру Росії + загострення Іран-Ізраїль",
        "description": "Україна завдала ударів по НПЗ Росії. Загострення між Ізраїлем та Іраном. Геополітична напруга підштовхнула ціни.",
        "category": "Геополітична подія", "impact": "positive",
    },
    "2024-09-03": {
        "title": "OPEC+ відкладає збільшення — побоювання надлишку",
        "description": "На фоні слабкого попиту та зростання видобутку поза OPEC картель відклав збільшення. Ринки побоювались надлишку у 2025.",
        "category": "Зміна попиту/пропозиції", "impact": "negative",
    },
    "2024-11-06": {
        "title": "Трамп переміг — зміна енергетичної політики США",
        "description": "Повернення drill baby drill — нарощування видобутку США. Ринки очікували зростання американської пропозиції та тиску на ціни.",
        "category": "Макроекономічний фактор", "impact": "negative",
    },
    # 2025
    "2025-01-10": {
        "title": "Нові санкції США проти Росії та Ірану",
        "description": "Масштабні санкції проти російської нафтової промисловості та танкерів. Побоювання перебоїв у постачанні підштовхнули ціни.",
        "category": "Геополітична подія", "impact": "positive",
    },
    "2025-04-03": {
        "title": "🚨 OPEC+ збільшила видобуток втричі від очікуваного + тарифи Трампа",
        "description": "Вісім країн OPEC+ несподівано оголосили збільшення на 411 тис б/д у травні — втричі більше за прогнози. Одночасно Трамп запровадив масштабні тарифи. Brent впав нижче $70. Подвійний удар: надлишок пропозиції + страхи рецесії.",
        "category": "Зміна попиту/пропозиції", "impact": "negative",
    },
    "2025-04-09": {
        "title": "Трамп ввів 90-денний мораторій на тарифи",
        "description": "90-денна пауза для більшості країн (крім Китаю). Ринки різко відновились.",
        "category": "Макроекономічний фактор", "impact": "positive",
    },
}

TICKER_KEYWORDS = {
    "BZ=F": ["Brent crude oil", "oil price", "OPEC", "crude oil"],
    "HO=F": ["heating oil", "diesel fuel", "diesel price"],
    "RB=F": ["gasoline price", "RBOB gasoline", "petrol price"],
}


def find_events_for_date(date: pd.Timestamp, window_days: int = 3) -> list:
    date_clean = date.tz_localize(None) if hasattr(date, 'tzinfo') and date.tzinfo else date
    events = []
    for event_date_str, event in ENERGY_EVENTS_DB.items():
        event_date = pd.Timestamp(event_date_str)
        delta = (date_clean - event_date).days
        if abs(delta) <= window_days:
            events.append({**event, "publishedAt": event_date_str,
                           "source": "Energy Markets Database",
                           "days_from_anomaly": int(delta)})
    events.sort(key=lambda x: abs(x["days_from_anomaly"]))
    return events


def fetch_news_api(ticker: str, date: pd.Timestamp, max_articles: int = 3) -> list:
    if not NEWS_API_KEY:
        return []
    keywords = TICKER_KEYWORDS.get(ticker, [ticker])
    query = " OR ".join(f'"{kw}"' for kw in keywords[:2])
    date_clean = date.tz_localize(None) if hasattr(date, 'tzinfo') and date.tzinfo else date
    try:
        response = requests.get(
            "https://newsapi.org/v2/everything",
            params={"q": query,
                    "from": (date_clean - timedelta(days=1)).strftime("%Y-%m-%d"),
                    "to": (date_clean + timedelta(days=1)).strftime("%Y-%m-%d"),
                    "language": "en", "sortBy": "relevancy",
                    "pageSize": max_articles, "apiKey": NEWS_API_KEY},
            timeout=10)
        data = response.json()
        if data.get("status") != "ok":
            return []
        return [{"title": a.get("title", ""), "description": a.get("description", ""),
                 "publishedAt": a.get("publishedAt", "")[:10],
                 "source": a.get("source", {}).get("name", ""),
                 "url": a.get("url", ""), "category": "Новини", "impact": "unknown"}
                for a in data.get("articles", [])]
    except Exception:
        return []


def fetch_news(ticker: str, date: pd.Timestamp, window_days: int = 3, max_articles: int = 5) -> list:
    db_events = find_events_for_date(date, window_days=window_days)
    date_clean = date.tz_localize(None) if hasattr(date, 'tzinfo') and date.tzinfo else date
    days_ago = (datetime.now() - date_clean.to_pydatetime()).days
    live_articles = fetch_news_api(ticker, date, 3) if days_ago <= 28 and NEWS_API_KEY else []
    all_articles = db_events + live_articles
    logger.info(f"News for {ticker} {str(date)[:10]}: {len(db_events)} DB + {len(live_articles)} live")
    return all_articles[:max_articles]


def format_news_context(articles: list) -> str:
    if not articles:
        return "Немає доступних новин для цього періоду."
    parts = []
    for i, a in enumerate(articles, 1):
        impact_str = {"positive": " [↑ Зростання цін]", "negative": " [↓ Падіння цін]"}.get(a.get("impact", ""), "")
        parts.append(
            f"[Подія {i}] {a.get('source','?')} ({a.get('publishedAt','')[:10]}){impact_str}\n"
            f"Заголовок: {a.get('title','')}\n"
            f"Деталі: {a.get('description','')}"
        )
    return "\n\n".join(parts)