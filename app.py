from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import streamlit as st
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, roc_auc_score

# Глазов, Удмуртская Республика
LATITUDE = 58.1408
LONGITUDE = 52.6742
TIMEZONE = "Europe/Moscow"
ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"

LOCAL_TODAY = datetime.now(ZoneInfo(TIMEZONE)).date()

st.set_page_config(page_title="Погода в Глазове", page_icon="🌦️", layout="wide")
st.title("Прогноз осадков — Глазов")
st.caption("Модель машинного обучения, обученная на исторических погодных данных Глазова (Удмуртия).")

DAILY_VARIABLES = [
    "precipitation_sum",
    "rain_sum",
    "temperature_2m_mean",
    "temperature_2m_max",
    "temperature_2m_min",
    "relative_humidity_2m_mean",
    "pressure_msl_mean",
    "wind_speed_10m_max",
]

@st.cache_data(ttl=24 * 60 * 60, show_spinner="Загружаем исторические данные для Глазова...")
def load_history(start: str, end: str) -> pd.DataFrame:
    params = {
        "latitude": LATITUDE,
        "longitude": LONGITUDE,
        "start_date": start,
        "end_date": end,
        "daily": ",".join(DAILY_VARIABLES),
        "timezone": TIMEZONE,
    }
    response = requests.get(ARCHIVE_URL, params=params, timeout=60)
    response.raise_for_status()
    payload = response.json()
    if "daily" not in payload or not payload["daily"].get("time"):
        raise ValueError("Сервис погоды не вернул исторические данные.")
    frame = pd.DataFrame(payload["daily"])
    frame["date"] = pd.to_datetime(frame["time"])
    frame = frame.drop(columns=["time"]).sort_values("date").reset_index(drop=True)
    return frame


def make_features(data: pd.DataFrame):
    """Признаки на дату d; целевой класс — наличие осадков в дату d+1."""
    x = data.copy().sort_values("date").reset_index(drop=True)
    x["target_date"] = x["date"] + pd.Timedelta(days=1)
    x["target"] = (x["precipitation_sum"].shift(-1).fillna(0) > 0.1).astype(int)
    x["target"] = x["target"].where(x["precipitation_sum"].shift(-1).notna())

    for lag in range(1, 8):
        x[f"precip_lag_{lag}"] = x["precipitation_sum"].shift(lag)
    x["precip_3d_sum"] = x["precipitation_sum"].rolling(3).sum()
    x["precip_7d_sum"] = x["precipitation_sum"].rolling(7).sum()
    x["target_dayofyear_sin"] = np.sin(2 * np.pi * x["target_date"].dt.dayofyear / 365.25)
    x["target_dayofyear_cos"] = np.cos(2 * np.pi * x["target_date"].dt.dayofyear / 365.25)
    x["target_month"] = x["target_date"].dt.month

    feature_columns = DAILY_VARIABLES + [
        *[f"precip_lag_{i}" for i in range(1, 8)],
        "precip_3d_sum", "precip_7d_sum", "target_dayofyear_sin",
        "target_dayofyear_cos", "target_month",
    ]
    x[feature_columns] = x[feature_columns].replace([float("inf"), -float("inf")], pd.NA)
    return x, feature_columns


@st.cache_resource(show_spinner="Обучаем модели на исторических данных Глазова...")
def train_models(start: str, end: str):
    history = load_history(start, end)
    featured, columns = make_features(history)
    usable = featured.dropna(subset=columns + ["target"]).copy()
    if len(usable) < 300 or usable["target"].nunique() < 2:
        raise ValueError("Недостаточно исторических данных для обучения. Попробуйте другой период.")

    split = int(len(usable) * 0.8)
    train, test = usable.iloc[:split], usable.iloc[split:]
    candidates = {
        "Random Forest": RandomForestClassifier(
            n_estimators=350, max_depth=12, min_samples_leaf=3,
            class_weight="balanced_subsample", random_state=42, n_jobs=-1,
        ),
        "Градиентный бустинг": HistGradientBoostingClassifier(
            max_iter=180, learning_rate=0.07, max_leaf_nodes=15, random_state=42,
        ),
    }
    scores = {}
    fitted = {}
    for name, model in candidates.items():
        model.fit(train[columns], train["target"].astype(int))
        probabilities = model.predict_proba(test[columns])[:, 1]
        predictions = (probabilities >= 0.5).astype(int)
        scores[name] = {
            "accuracy": accuracy_score(test["target"].astype(int), predictions),
            "auc": roc_auc_score(test["target"].astype(int), probabilities)
            if test["target"].nunique() > 1 else float("nan"),
        }
        fitted[name] = model

    best_name = max(scores, key=lambda name: scores[name]["auc"] if pd.notna(scores[name]["auc"]) else -1)
    # Переобучаем выбранную модель на всей доступной размеченной истории.
    best_model = candidates[best_name]
    best_model.fit(usable[columns], usable["target"].astype(int))
    latest = featured.dropna(subset=columns).iloc[[-1]].copy()
    # Последний полный день истории — вчера; прогнозируем на завтра.
    latest["target_date"] = latest["date"] + pd.Timedelta(days=2)
    latest["target_dayofyear_sin"] = np.sin(2 * np.pi * latest["target_date"].dt.dayofyear / 365.25)
    latest["target_dayofyear_cos"] = np.cos(2 * np.pi * latest["target_date"].dt.dayofyear / 365.25)
    latest["target_month"] = latest["target_date"].dt.month
    probability = float(best_model.predict_proba(latest[columns])[0, 1])
    return history, scores, best_name, probability, latest["target_date"].iloc[0]


with st.sidebar:
    st.header("Параметры обучения")
    start_date = st.date_input("Начало исторического периода", value=date(2010, 1, 1), max_value=LOCAL_TODAY - timedelta(days=30))
    st.write("Город: **Глазов, Удмуртия**")
    st.write(f"Координаты: {LATITUDE:.4f}, {LONGITUDE:.4f}")
    st.caption("Источник исторических данных: Open-Meteo Archive API.")

try:
    end_date = LOCAL_TODAY - timedelta(days=1)
    if start_date >= end_date:
        st.error("Дата начала должна быть раньше даты окончания исторического периода.")
        st.stop()
    history, scores, best_name, probability, forecast_date = train_models(
        start_date.isoformat(), end_date.isoformat()
    )

    st.subheader(f"Прогноз на {pd.Timestamp(forecast_date).strftime('%d.%m.%Y')}")
    left, right = st.columns(2)
    with left:
        st.metric("Вероятность осадков по модели", f"{probability * 100:.1f}%")
    with right:
        rain_class = int(probability >= 0.5)
        st.metric("Бинарный прогноз (0/1)", f"{rain_class} — {'осадки ожидаются' if rain_class else 'осадки не ожидаются'}")

    st.info(f"Используемая модель: **{best_name}**. Порог классификации: 50%.")
    st.subheader("Качество моделей на отложенной выборке")
    metrics = pd.DataFrame(scores).T.rename(columns={"accuracy": "Accuracy", "auc": "ROC-AUC"})
    st.dataframe(metrics.style.format("{:.3f}"), use_container_width=True)

    st.subheader("Исторические осадки в Глазове")
    chart_data = history.set_index("date")["precipitation_sum"].tail(365)
    st.line_chart(chart_data, y_label="Осадки, мм", x_label="Дата")
    st.caption(f"В обучении использовано {len(history):,} дневных наблюдений. Данные обновляются при повторной загрузке не чаще одного раза в сутки.")
except requests.RequestException as error:
    st.error("Не удалось получить данные Open-Meteo. Проверьте подключение к интернету и повторите попытку.")
    st.exception(error)
except Exception as error:
    st.error(f"Не удалось построить прогноз: {error}")
