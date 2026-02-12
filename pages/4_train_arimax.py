import streamlit as st
import pandas as pd
from db import load_historical_data, save_results, DB_PATH
from data_processing import make_stationary_logdiff
from modeling.training import train_sarimax
from modeling.forecasting import forecast_and_invert
from modeling.metrics import compute_metrics

st.header("Тренування ARIMAX")

df = load_historical_data()

if df is None:
    st.warning("Спочатку створіть historical_data")
else:
    s = df.set_index("Date")

    # підготовка трансформованих рядів
    y = make_stationary_logdiff(s["Y_Food_Level"])
    X = s.drop(columns=["Y_Food_Level"]).apply(lambda col: make_stationary_logdiff(col))
    X_sync = X.loc[y.index]

    st.write("Кількість точок для навчання:", len(y))

    # введення параметрів через UI
    col1, col2 = st.columns(2)
    with col1:
        p = st.number_input("p (AR)", min_value=0, max_value=5, value=1, step=1)
        d = st.number_input("d (diff)", min_value=0, max_value=2, value=0, step=1)
        q = st.number_input("q (MA)", min_value=0, max_value=5, value=1, step=1)
    with col2:
        P = st.number_input("P (seasonal AR)", min_value=0, max_value=2, value=1, step=1)
        D = st.number_input("D (seasonal diff)", min_value=0, max_value=1, value=0, step=1)
        Q = st.number_input("Q (seasonal MA)", min_value=0, max_value=2, value=1, step=1)
        m = st.number_input("m (seasonal period)", min_value=1, max_value=24, value=12, step=1)

    # кнопка тренування
    if st.button("Навчити модель з обраними параметрами"):
        try:
            split_idx = int(len(y) * 0.8)
            Y_train, Y_test = y[:split_idx], y[split_idx:]
            X_train, X_test = X_sync[:split_idx], X_sync[split_idx:]

            st.info("Навчання моделі... це може зайняти деякий час.")
            model_fit = train_sarimax(
                Y_train,
                X_train,
                order=(p, d, q),
                seasonal_order=(P, D, Q, m)
            )

            # прогноз
            forecast_transformed = model_fit.get_prediction(
                start=len(Y_train),
                end=len(y) - 1,
                exog=X_test
            )

            pred_mean = forecast_transformed.predicted_mean

            last_obs_level = float(s["Y_Food_Level"].iloc[split_idx])
            df_forecasted = forecast_and_invert(
                model_fit,
                steps=len(pred_mean),
                exog_future=X_test,
                last_level=last_obs_level
            )

            df_forecasted.index = Y_test.index
            actual_levels = s["Y_Food_Level"].loc[Y_test.index]
            df_forecasted["actual"] = actual_levels.values

            df_forecasted = df_forecasted.rename(
                columns={
                    "forecast_level": "forecast",
                    "lower_level": "lower_ci",
                    "upper_level": "upper_ci"
                }
            )

            metrics = compute_metrics(
                df_forecasted["actual"].values,
                df_forecasted["forecast"].values
            )

            st.success("Модель натреновано")
            st.write("AIC:", model_fit.aic)
            st.write("RMSE:", round(metrics["RMSE"], 4))
            st.write("MAPE:", f"{metrics['MAPE']:.2f}%")

            # збереження результату в сесії
            st.session_state["forecast_df"] = df_forecasted

        except Exception as e:
            st.error("Помилка під час навчання/прогнозування: " + str(e))

    if "forecast_df" in st.session_state:
        df_forecasted = st.session_state["forecast_df"]

        st.subheader("Прогноз (тестовий період)")
        st.line_chart(
            pd.DataFrame({
                "actual": df_forecasted["actual"],
                "forecast": df_forecasted["forecast"]
            }, index=df_forecasted.index)
        )

        if st.button("Зберегти результати у таблицю results"):
            try:
                save_results(df_forecasted)
                st.success("Результати збережено у таблицю results")

            except Exception as e:
                st.error("Не вдалося зберегти результати: " + str(e))
