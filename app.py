import streamlit as st


st.set_page_config(
    page_title="Madrid Airbnb | Market Intelligence",
    page_icon="M",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
        """
        <style>
            [data-testid="stSidebar"] {
                background-color: #e9eee8 !important;
            }
            [data-testid="stSidebarNav"] {
                color: #142722 !important;
            }
            [data-testid="stSidebarNav"] * {
                color: #142722 !important;
                opacity: 1 !important;
            }
            [data-testid="stSidebarNavSectionHeader"],
            [data-testid="stSidebarNavSectionHeader"] * {
                color: #142722 !important;
                opacity: 1 !important;
            }
            [data-testid="stSidebarNavLink"] {
                background-color: #ffffff !important;
                color: #142722 !important;
            }
            [data-testid="stSidebarNavLink"] p { color: #142722 !important; }
            [data-testid="stSidebarNavLink"]:hover { background-color: #ffffff !important; }
            [data-testid="stSidebarNavLink"][aria-current="page"] {
                background-color: #ffffff !important;
                color: #142722 !important;
            }
            [data-testid="stSidebarNavLink"][aria-current="page"] * {
                color: #142722 !important;
            }
        </style>
        """,
        unsafe_allow_html=True,
)

pages = {
    "Market Intelligence": [
        st.Page("dashboard.py", title="Executive Dashboard", default=True),
        st.Page("pages/00_Market_Explorer.py", title="Market Explorer"),
        st.Page("pages/02_Madrid_Tension_Map.py", title="Madrid Tension Map"),
        st.Page("pages/06_About_Project.py", title="About the Project"),
    ],
    "Exploitation Intensity": [
        st.Page("pages/01_Clustering_Explorer.py", title="Clustering Explorer"),
        st.Page("pages/02_Prediction_Engine.py", title="Prediction Engine"),
        st.Page("pages/03_Explainable_AI_SHAP.py", title="Explainable AI — SHAP"),
    ],
    "Model Performance": [
        st.Page("pages/05_Model_Performance.py", title="Model Performance"),
    ],
    "Economic Performance Analyzer": [
        st.Page("pages/07_Economic_Performance.py", title="Economic Performance Analyzer"),
    ],
    "Airbnb vs Residential": [
        st.Page("pages/09_Airbnb_vs_Residential.py", title="Airbnb vs Residential"),
    ],
    "Scenario Simulator": [
        st.Page("pages/04_Scenario_Simulator.py", title="Scenario Simulator"),
    ],
    "Data Explorer": [
        st.Page("pages/08_Data_Explorer.py", title="Data Explorer"),
    ]
}

page = st.navigation(pages, position="sidebar", expanded=True)
page.run()
# Prueba de sincronizacion con GitHub