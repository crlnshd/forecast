import streamlit as st
from db import load_historical_data
from data_processing import adf_test, make_stationary_logdiff

st.header("Підготовка даних та перевірка стаціонарності")

df = load_historical_data()
if df is None:
    st.warning("Спочатку створіть historical_data")
else:
    st.subheader("Огляд даних")
    st.dataframe(df.head(6))
        # ADF для Y
    if st.button("Запустити ADF тест для Y_Food_Level"):
        s = df.set_index("Date")["Y_Food_Level"]
        res = adf_test(s)
        st.write("ADF-Statistic:", res["adf_stat"])
        st.write("p-value:", res["pvalue"])
        if res["pvalue"] < 0.05:
            st.success("Ряд виглядає стаціонарним (p < 0.05)")
        else:
            st.info("Ряд не є стаціонарним (p >= 0.05). Рекомендується диференціювання")
    st.markdown("---")
    st.write("Трансформації (логарифм + диференціювання) - для використання в ARIMAX")
    if st.button("Показати log().diff() для Y та екзогенних"):
        s = df.set_index("Date")
        y_logdiff = make_stationary_logdiff(s["Y_Food_Level"])
        st.write("Y (log.diff) - перші рядки:")
        st.write(y_logdiff.head())
        x_cols = [c for c in s.columns if c != "Y_Food_Level"]
        st.write("Приклад трансформації для екзогенних змінних (USD):")
        st.write(make_stationary_logdiff(s["X2_USD_Rate"]).head())