# AeroNe

## Description

AeroNe is a multi-component project for generating synthetic tweets, running text-embedding + classification inference, orchestrating batch predictions with Apache Airflow, and providing a Streamlit-based UI for testing models locally. The repository includes two FastAPI services (a fake tweet generator and a prediction service), Dockerfiles for containerization, an Airflow DAG to run batch predictions and persist them to Postgres, and a Streamlit app for manual model testing.

## Features

- Fake tweet micro-batch generation (API)
- Model inference API using a SentenceTransformer embedder + XGBoost classifier
- Airflow DAG (`aero_dag`) to orchestrate generation → prediction → persistence
- Streamlit UI for interactive model testing
- Dockerfiles and a `docker-compose.yaml` (Airflow stack) for containerized runs

## Prerequisites

- Python 3.12 (project Dockerfiles and virtualenv examples use 3.12)
- Docker & Docker Compose (if running via containers)
- PostgreSQL instance for Airflow / data persistence when running the DAG

## Installation

1. (Optional) Create and activate a virtual environment:

```bash
python3.12 -m venv env
source env/bin/activate
pip install --upgrade pip
```

2. Install dependencies for the component(s) you plan to run. Examples:

```bash
# Root consolidated requirements (optional)
pip install -r requirements.txt

# FastAPI fake generator
cd src/fastapi_predict
pip install -r requirements.txt

# FastAPI prediction service
cd ../fastapi-batch
pip install -r requirements.txt

# Streamlit UI (if present)
cd ../../streamlit
pip install -r requirements.txt
```

Note: The repository contains multiple component-specific `requirements.txt` files. Use them selectively for the services you run.

## Project structure

- `docker-compose.yaml` — Airflow compose configuration (root)
- `.env` — Environment variables used by the Airflow setup
- `requirements.txt` — Consolidated dependency list for the repository
- `src/`
  - `airflow/dags/aero.py` — Airflow DAG performing generation → predict → create table → save
  - `fastapi_predict/` — Fake tweet generator service
    - `main.py` — `GET /batch` micro-batch generator and `GET /health`
    - `requirements.txt`, `dockerfile`
  - `fastapi-batch/` — Prediction service
    - `main.py` — Prediction endpoint `POST /predict` using embedding + model
    - `requirements.txt`, `dockerfile`
  - `app.py` — Streamlit model tester (also a `streamlit/` copy exists)
  - `data_processing.ipynb` — Jupyter notebook for data processing / exploration
  - `test.py` — Example script demonstrating batch fetch, predictions, and Postgres insertion
- `streamlit/` — Streamlit app, Dockerfile, and (optional) requirements for UI
- `data/` — Sample CSV files referenced by notebooks/scripts

## How to run (development)

Run fake tweet generator service:

```bash
cd src/fastapi_predict
uvicorn main:app --host 0.0.0.0 --port 8002
# GET /batch -> http://localhost:8002/batch
```

Run model prediction service:

```bash
cd src/fastapi-batch
uvicorn main:app --host 0.0.0.0 --port 8004
# POST /predict -> http://localhost:8004/predict
```

Run Streamlit model tester:

```bash
cd src
streamlit run app.py
# or if using the folder copy: streamlit run streamlit/app.py
```

Run Airflow (containerized)

1. Ensure `.env` values match your environment (DB host, credentials).
2. From the repository root run:

```bash
docker compose up -d
docker compose logs -f
```

The `aero_dag` is defined in `src/airflow/dags/aero.py`. It expects service hostnames `fastapi-predict:8002` and `fastapi-batch:8004` when run inside Docker Compose.

## API summary

- Fake tweet generator (`src/fastapi_predict/main.py`)
  - `GET /batch` — returns a micro-batch of fake tweets (JSON list)
  - `GET /health` — health check

- Prediction service (`src/fastapi-batch/main.py`)
  - `POST /predict` — accepts `{"text":"..."}` and returns `{ "text": "<cleaned>", "prediction": <int> }`
  - `GET /health` — health check

## Examples

- `src/test.py` demonstrates fetching a micro-batch, calling the prediction endpoint for each tweet, and inserting the results into Postgres. Use this as a reference for programmatic integration.

## Models and data

The prediction service expects model artifacts (embedding model directory and `xgboost.joblib`) to be available at runtime. In containerized builds the Dockerfiles reference `/app/models` or local `src/models/`; these artifacts are not included in the repository and must be provided prior to running the prediction service.

## Notes and important configuration

- Airflow DAG uses a PostgresHook with connection id `tweets_db`. Configure this connection in Airflow before running the DAG.
- Docker Compose service hostnames referenced by the DAG (`fastapi-predict` and `fastapi-batch`) must match your Compose service names or network aliases.
- NLTK stopwords may be downloaded during Docker image build (see `src/fastapi-batch/dockerfile`).

## License

No `LICENSE` file was found in the repository. The project license is not specified.

## Contact / Next steps

If you'd like, I can commit this `README.md` to the repository, or help with creating a minimal `LICENSE` file or adding instructions to place model artifacts where the services expect them.
