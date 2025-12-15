# Utilisation de l'image officielle Airflow
FROM apache/airflow:2.9.1

# Passer en root pour installer des dépendances système si nécessaire
USER root
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
    build-essential \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

# Repasser en utilisateur airflow pour installer les paquets Python
USER airflow

# Copie du requirements.txt
COPY requirements.txt /requirements.txt

# Installation des dépendances
RUN pip install --no-cache-dir -r /requirements.txt
