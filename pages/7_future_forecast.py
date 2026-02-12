import streamlit as st
import pandas as pd
import altair as alt
import scipy.stats as st_norm

from db import load_historical_data
from data_processing import make_stationary_logdiff
from modeling.training import train_sarimax
from modeling.forecasting import forecast_and_invert

st.header("Прогноз цін на майбутнє")

df = load_historical_data()

if df is None:
    st.warning("Створіть historical_data")
    st.stop()

s = df.set_index("Date")

y = make_stationary_logdiff(s["Y_Food_Level"])
X = s.drop(columns=["Y_Food_Level"]).apply(lambda col: make_stationary_logdiff(col))
X_sync = X.loc[y.index]

period_choice = st.selectbox(
    "Виберіть горизонт прогнозу:",
    ["3 місяці", "6 місяців", "12 місяців"]
)

steps = {"3 місяці": 3, "6 місяців": 6, "12 місяців": 12}[period_choice]

st.write(f"Прогнозуємо на {steps} місяців вперед")


if st.button("Запустити прогноз"):
    try:
        st.info("Навчання моделі на всіх даних...")

        model_fit = train_sarimax(
            y,
            X_sync,
            order=(1, 0, 1),
            seasonal_order=(1, 0, 1, 12)
        )

        st.success("Модель натреновано")

        last_level = float(s["Y_Food_Level"].iloc[-1])

        # майбутні екзогенні значення
        X_future = pd.DataFrame(
            [X_sync.iloc[-1].values] * steps,
            columns=X_sync.columns
        )

        df_future = forecast_and_invert(
            model_fit,
            steps=steps,
            exog_future=X_future,
            last_level=last_level
        )

        # дати для прогнозу
        future_dates = pd.date_range(
            start=s.index[-1] + pd.offsets.MonthBegin(1),
            periods=steps,
            freq="MS"
        )

        df_future.index = future_dates

        st.session_state["future_forecast"] = df_future

    except Exception as e:
        st.error(f"Помилка прогнозування: {e}")


if "future_forecast" in st.session_state:

    df_future = st.session_state["future_forecast"]

    st.subheader("Прогноз рівня цін з датами")

    # динамічний зум
    min_val = df_future["lower_ci"].min()
    max_val = df_future["upper_ci"].max()
    pad = (max_val - min_val) * 0.15

    base = alt.Chart(df_future.reset_index()).encode(
        x=alt.X("index:T", title="Дата"),
        tooltip=["index:T", "forecast", "lower_ci", "upper_ci"]
    )

    band = base.mark_area(
        opacity=0.25,
        color="#99BBFF"
    ).encode(
        y=alt.Y("lower_ci:Q"),
        y2="upper_ci:Q"
    )

    line = base.mark_line(
        color="#3366FF",
        strokeWidth=3
    ).encode(
        y=alt.Y(
            "forecast:Q",
            title="Рівень цін",
            scale=alt.Scale(domain=[min_val - pad, max_val + pad])
        )
    )

    st.altair_chart((band + line).interactive(), use_container_width=True)

    # аналіз ймовірностей
    st.subheader("Ймовірність зростання цін")

    last_price = float(s["Y_Food_Level"].iloc[-1])

    std_est = (df_future["upper_ci"] - df_future["lower_ci"]) / 4
    z = (df_future["forecast"] - last_price) / std_est
    prob = st_norm.norm.cdf(z) * 100

    df_prob = pd.DataFrame({
        "date": df_future.index,
        "prob_up": prob
    })

    prob_chart = alt.Chart(df_prob).mark_line(
        color="#28A745",
        strokeWidth=3
    ).encode(
        x="date:T",
        y=alt.Y(
            "prob_up:Q",
            title="Ймовірність (%)",
            scale=alt.Scale(domain=[0, 100])
        ),
        tooltip=["date:T", "prob_up"]
    )

    st.altair_chart(prob_chart.interactive(), use_container_width=True)

    avg_prob = prob.mean()

    st.markdown(f"""
### Середня ймовірність зростання цін у наступні {steps} місяців:

## **{avg_prob:.3f}%**
""")

    if avg_prob > 60:
        st.success("Висока ймовірність подальшого зростання цін")
    elif avg_prob > 40:
        st.warning("Невизначений тренд")
    else:
        st.error("Висока ймовірність зниження цін")

    st.subheader("Таблиця прогнозу")
    st.dataframe(df_future)
