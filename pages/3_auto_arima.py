import streamlit as st
import json

from db import (
    DB_PATH,
    load_historical_data,
)

# імпорт допоміжних модулів
try:
    from data_processing import make_stationary_logdiff
except Exception as e:
    st.error(
        "Не вдалось імпортувати модуль. Перевірте файл data_processing.py\n" + str(e)
    )

st.header("Автоматичний підбір параметрів (auto_arima)")

df = load_historical_data()

if df is None:
    st.warning("Створіть historical_data")
else:
    s = df.set_index("Date")

# підготовка трансформованих рядів
y = make_stationary_logdiff(s["Y_Food_Level"])
X = s.drop(columns=["Y_Food_Level"]).apply(lambda col: make_stationary_logdiff(col))

# синхронізація індексів
X_sync = X.loc[y.index]
st.write("Ряд для пошуку параметрів готовий. Розмір:", len(y))

if st.button("Підібрати (запустити auto_arima)"):
    try:
        import pmdarima as pm
        model_auto = pm.auto_arima(
            y,
            exogenous=X_sync,
            seasonal=True,
            m=12,
            stepwise=True,
            suppress_warnings=True,
            error_action='ignore',
            max_p=5,
            max_q=5,
            max_P=2,
            max_Q=2,
            max_D=1
        )

        st.success("auto_arima завершено")
        st.write("Оптимальний порядок (p,d,q):", model_auto.order)
        st.write("Сезонний порядок (P,D,Q,m):", model_auto.seasonal_order)

        conf = {
            "order": model_auto.order,
            "seasonal_order": model_auto.seasonal_order
        }

        st.json(conf)

        if st.button("Зберегти конфіг як auto_arima_config.json"):
            with open("auto_arima_config.json", "w") as f:
                json.dump(conf, f, indent=2)
                st.success("Збережено auto_arima_config.json")

    except Exception as e:
        st.error("Не вдалося виконати auto_arima. Перевірте бібліотеку pmdarima\n" + str(e))
