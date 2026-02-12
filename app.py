import streamlit as st

st.set_page_config(page_title="ARIMAX", layout="wide")
st.title("Прогнозування цін на продукти харчування")

st.write("Виберіть розділ у меню зліва")

pages = [
    st.Page("pages/1_data_overview.py", title="Дані (огляд)"),
    st.Page("pages/2_data_preprocessing.py", title="Підготовка даних та ADF"),
    st.Page("pages/3_auto_arima.py", title="Підібрати параметри" ),
    st.Page("pages/4_train_arimax.py", title="Навчання ARIMAX"),
    st.Page("pages/5_results_visualization.py", title="Візуалізація результатів"),
    st.Page("pages/7_future_forecast.py",title="Прогнозування майбутнього"),
]

pg = st.navigation(pages, position="sidebar", expanded=True)
pg.run()