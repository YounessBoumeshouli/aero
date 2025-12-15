import os

# Nom du dossier racine
BASE_DIR = "aerostream_project"

# ---------------------------------------------------------
# CONTENU DES FICHIERS
# ---------------------------------------------------------

REQUIREMENTS_CONTENT = """apache-airflow-providers-postgres
pandas
numpy
scikit-learn
sentence-transformers
chromadb
psycopg2-binary
streamlit
plotly
matplotlib
"""

DOCKERFILE_CONTENT = """# Utilisation de l'image officielle Airflow
FROM apache/airflow:2.9.1

# Passer en root pour installer des dépendances système si nécessaire
USER root
RUN apt-get update && \\
    apt-get install -y --no-install-recommends \\
    build-essential \\
    && apt-get clean \\
    && rm -rf /var/lib/apt/lists/*

# Repasser en utilisateur airflow pour installer les paquets Python
USER airflow

# Copie du requirements.txt
COPY requirements.txt /requirements.txt

# Installation des dépendances
RUN pip install --no-cache-dir -r /requirements.txt
"""

SQL_INIT_CONTENT = """-- Création de la base de données pour le projet
CREATE DATABASE aerostream_db;

-- On se connecte à cette base pour s'assurer que l'utilisateur a les droits
GRANT ALL PRIVILEGES ON DATABASE aerostream_db TO airflow;
"""

DOCKER_COMPOSE_CONTENT = """version: '3.8'

x-airflow-common: &airflow-common
  build: .
  env_file:
    - .env
  environment:
    &airflow-common-env
    AIRFLOW__CORE__EXECUTOR: LocalExecutor
    AIRFLOW__DATABASE__SQL_ALCHEMY_CONN: postgresql+psycopg2://airflow:airflow@postgres/airflow
    AIRFLOW__CORE__FERNET_KEY: ''
    AIRFLOW__CORE__DAGS_ARE_PAUSED_AT_CREATION: 'true'
    AIRFLOW__CORE__LOAD_EXAMPLES: 'false'
    # Variables pour ton projet
    CHROMA_DB_HOST: chromadb
    CHROMA_DB_PORT: 8000
    POSTGRES_PROJECT_DB: aerostream_db
  volumes:
    - ./dags:/opt/airflow/dags
    - ./data:/opt/airflow/data
    - ./scripts:/opt/airflow/scripts
  depends_on:
    &airflow-common-depends-on
    postgres:
      condition: service_healthy

services:
  # 1. Base de données PostgreSQL (Airflow + AeroStream Data)
  postgres:
    image: postgres:13
    environment:
      POSTGRES_USER: airflow
      POSTGRES_PASSWORD: airflow
      POSTGRES_DB: airflow
    volumes:
      - postgres-db-volume:/var/lib/postgresql/data
      - ./sql/init.sql:/docker-entrypoint-initdb.d/init.sql
    ports:
      - "5432:5432"
    healthcheck:
      test: ["CMD", "pg_isready", "-U", "airflow"]
      interval: 5s
      retries: 5

  # 2. Base Vectorielle ChromaDB
  chromadb:
    image: chromadb/chroma:latest
    environment:
      - IS_PERSISTENT=TRUE
    volumes:
      - chroma-data:/chroma/chroma
    ports:
      - "8000:8000"
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:8000/api/v1/heartbeat"]
      interval: 30s
      timeout: 10s
      retries: 3

  # 3. Airflow (Standalone)
  airflow:
    <<: *airflow-common
    command: bash -c "airflow db migrate && airflow users create --username admin --firstname Admin --lastname User --role Admin --email admin@example.com --password admin && airflow standalone"
    ports:
      - "8080:8080"
    healthcheck:
      test: ["CMD", "curl", "--fail", "http://localhost:8080/health"]
      interval: 30s
      timeout: 30s
      retries: 5

  # 4. Dashboard Streamlit
  streamlit:
    build: .
    command: streamlit run /opt/airflow/scripts/dashboard.py --server.port 8501 --server.address 0.0.0.0
    volumes:
      - ./scripts:/opt/airflow/scripts
      - ./data:/opt/airflow/data
    ports:
      - "8501:8501"
    environment:
      - POSTGRES_HOST=postgres
      - POSTGRES_DB=aerostream_db
      - POSTGRES_USER=airflow
      - POSTGRES_PASSWORD=airflow
    depends_on:
      - postgres

volumes:
  postgres-db-volume:
  chroma-data:
"""

# Placeholder pour le dashboard pour éviter que le container crash au démarrage
DASHBOARD_PLACEHOLDER = """import streamlit as st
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
"""

# ---------------------------------------------------------
# LOGIQUE DE CRÉATION
# ---------------------------------------------------------

def create_structure():
    # 1. Création des dossiers
    directories = [
        os.path.join(BASE_DIR, "dags"),
        os.path.join(BASE_DIR, "data"),
        os.path.join(BASE_DIR, "scripts"),
        os.path.join(BASE_DIR, "sql"),
    ]

    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        print(f"✅ Dossier créé : {directory}")

    # 2. Création des fichiers avec contenu
    files = {
        os.path.join(BASE_DIR, "requirements.txt"): REQUIREMENTS_CONTENT,
        os.path.join(BASE_DIR, "Dockerfile"): DOCKERFILE_CONTENT,
        os.path.join(BASE_DIR, "docker-compose.yml"): DOCKER_COMPOSE_CONTENT,
        os.path.join(BASE_DIR, "sql", "init.sql"): SQL_INIT_CONTENT,
        os.path.join(BASE_DIR, ".env"): "", # Fichier vide pour éviter les warnings
        os.path.join(BASE_DIR, "scripts", "dashboard.py"): DASHBOARD_PLACEHOLDER,
        os.path.join(BASE_DIR, "dags", ".gitkeep"): "", # Pour s'assurer que le dossier existe
        os.path.join(BASE_DIR, "data", ".gitkeep"): ""
    }

    for filepath, content in files.items():
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(content)
        print(f"📄 Fichier créé : {filepath}")

    print("\n" + "="*50)
    print(f"🎉 Projet '{BASE_DIR}' initialisé avec succès !")
    print("="*50)
    print("Prochaines étapes :")
    print(f"1. cd {BASE_DIR}")
    print("2. docker-compose up --build")

if __name__ == "__main__":
    create_structure()