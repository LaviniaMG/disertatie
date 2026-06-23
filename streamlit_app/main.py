"""FinPlan — Enterprise Planning Platform entry point."""
import streamlit as st
import os

try:
    from dotenv import load_dotenv as _load_dotenv
    _load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"), override=False)
except Exception:
    pass

st.set_page_config(
    page_title="FinPlan — Enterprise FP&A",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded",
)

planning = [
    st.Page("pages/1_Dashboard.py",          title="Dashboard"),
    st.Page("pages/2_Analiza_Scenarii.py",   title="Analiza Scenarii"),
    st.Page("pages/11_Scenario_Registry.py", title="Registru Scenarii"),
    st.Page("pages/3_Ajustari.py",           title="Ajustari"),
    st.Page("pages/4_Ipoteze_AI.py",         title="Ipoteze AI"),
]

analytics = [
    st.Page("pages/5_Analiza_Abaterilor.py", title="Analiza Abaterilor"),
    st.Page("pages/7_Rapoarte_CFO.py",       title="Rapoarte CFO"),
]

admin = [
    st.Page("pages/10_Workflow_Aprobare.py", title="Workflow Aprobare"),
    st.Page("pages/8_Configurare.py",        title="Configurare"),
    st.Page("pages/9_Model_Training.py",     title="Sistem Prognoza"),
]

pg = st.navigation({
    "Planning": planning,
    "Analytics": analytics,
    "Administration": admin,
})
pg.run()
