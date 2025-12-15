import streamlit as st
import pandas as pd
import psycopg2
import os

st.set_page_config(page_title="AeroStream Analytics", layout="wide")

st.title("✈️ AeroStream Analytics Dashboard")

st.info("Le dashboard est prêt. Connectez la base de données et lancez le pipeline Airflow pour voir les données.")

# Test de connexion (Optionnel)
st.sidebar.header("Status")
try:
    conn = psycopg2.connect(
        host=os.getenv("POSTGRES_HOST"),
        database=os.getenv("POSTGRES_DB"),
        user=os.getenv("POSTGRES_USER"),
        password=os.getenv("POSTGRES_PASSWORD")
    )
    st.sidebar.success("Base de données connectée ✅")
    conn.close()
except Exception as e:
    st.sidebar.error(f"Erreur connexion DB: {e}")
