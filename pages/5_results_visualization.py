import streamlit as st
import pandas as pd
from db import DB_PATH, load_results

st.header("Візуалізація збережених результатів")
st.write("База даних:", DB_PATH.resolve())

if not DB_PATH.exists():
    st.warning("БД не знайдена")
    st.stop()

df_res = load_results()

if df_res is None or df_res.empty:
    st.info("Таблиця results відсутня. Збережіть результати після тренуванн")
    st.stop()

df_res = df_res.set_index("Date")

st.subheader("Огляд результатів (15 останніх рядків)")
st.dataframe(df_res.tail(15))

st.line_chart(
    df_res[["actual", "forecast"]].dropna()
)

st.write("Інтервали довіри (lower/upper):")
st.area_chart(
    df_res[["lower_ci", "upper_ci"]].dropna()
)
