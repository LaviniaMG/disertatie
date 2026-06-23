"""
FinPlan — Entry point principal.

Rulare:
    streamlit run streamlit_app/app.py

Foloseste st.navigation() (Streamlit 1.36+) pentru a controla
meniul lateral fara iconite si cu etichete in romana.
"""
import streamlit as st
import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

st.set_page_config(
    page_title="FinPlan — FP&A Bancar",
    layout="wide",
    page_icon=None,
    initial_sidebar_state="expanded",
)

_DIR = os.path.dirname(__file__)

pages = [
    st.Page(os.path.join(_DIR, "pages", "1_Dashboard.py"),
            title="Dashboard",           url_path="dashboard"),
    st.Page(os.path.join(_DIR, "pages", "2_Analiza_Scenarii.py"),
            title="Analiza Scenarii",    url_path="scenarii-analiza"),
    st.Page(os.path.join(_DIR, "pages", "5_Analiza_Abaterilor.py"),
            title="Analiza Abaterilor",  url_path="abateri"),
    st.Page(os.path.join(_DIR, "pages", "3_Ajustari.py"),
            title="Ajustari",            url_path="ajustari"),
    st.Page(os.path.join(_DIR, "pages", "4_Ipoteze_AI.py"),
            title="Ipoteze AI",          url_path="ipoteze"),
    st.Page(os.path.join(_DIR, "pages", "6_Narrative_Reporting.py"),
            title="Explicator Prognoze", url_path="explicator"),
    st.Page(os.path.join(_DIR, "pages", "7_Rapoarte_CFO.py"),
            title="Rapoarte CFO",        url_path="rapoarte"),
    st.Page(os.path.join(_DIR, "pages", "8_Configurare.py"),
            title="Configurare",         url_path="configurare"),
    st.Page(os.path.join(_DIR, "pages", "9_Model_Training.py"),
            title="Sistem Prognoza",     url_path="prognoza"),
    st.Page(os.path.join(_DIR, "pages", "10_Workflow_Aprobare.py"),
            title="Workflow Aprobare",   url_path="workflow"),
    st.Page(os.path.join(_DIR, "pages", "11_Scenario_Registry.py"),
            title="Registru Scenarii",   url_path="scenarii"),
]

pg = st.navigation(pages, position="sidebar", expanded=True)
pg.run()
