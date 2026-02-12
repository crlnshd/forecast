import streamlit as st
from db import DB_PATH, load_historical_data, ensure_example_db

st.header("Дані")
st.write("Локальна БД:", DB_PATH)

if not DB_PATH.exists():
    st.warning("БД не знайдена")
    if st.button("Створити БД"):
        ensure_example_db()
        st.success("БД створена")
else:
    df = load_historical_data()
    if df is None:
        st.error("Таблиця historical_data відсутня або пошкоджена")
    else:
        st.subheader("Перші рядки historical_data")
        st.dataframe(df.head(10))
        st.markdown(f"Кількість записів: {len(df)}")
