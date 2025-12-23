from airflow import DAG
from airflow.operators.python import PythonOperator
from datetime import datetime
import requests
import random
from  airflow.providers.postgres.hooks.postgres import PostgresHook

def generate_fake_data(**kwargs):
    response = requests.get(
        "http://fastapi-predict:8002/batch",
        params={"batch_size": random.choice([2, 4, 5])}
    )
    kwargs['ti'].xcom_push(key='tweets', value=response.json())

def model_predictions(**kwargs):
    ti = kwargs['ti']
    data = ti.xcom_pull(task_ids='generate_tweets', key='tweets')
    for i in data:
        r = requests.post(
            "http://fastapi-batch:8004/predict",
            json={"text": i["text"]}
        )
        response_data = r.json()
        i["prediction"] = response_data["prediction"]

    ti.xcom_push(key='tweets', value=data)
def create_db_table() :
    pg_hook = PostgresHook(postgres_conn_id="tweets")
    create_table_sql  = """ 
            CREATE TABLE IF NOT EXISTS tweets (
            id SERIAL PRIMARY KEY,
            airline_sentiment_confidence FLOAT NOT NULL,
            airline TEXT NOT NULL,
            negativereason TEXT,
            tweet_created TIMESTAMP NOT NULL,
            text TEXT NOT NULL,
            prediction INTEGER NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """
    pg_hook.run(create_table_sql)
def save_To_db(**kwargs) :
    ti = kwargs['ti']
    data = ti.xcom_pull(task_ids="predict_tweets" , key="tweets")
    rows = [
    (
        tweet["airline_sentiment_confidence"], 
        tweet["airline"],                       
        tweet["negativereason"],                
        tweet["tweet_created"],                 
        tweet["text"],                          
        tweet["prediction"]                      
    )
    for tweet in data  
]
    pg_hook  = PostgresHook(postgres_conn_id="tweets")
    pg_hook.insert_rows(
    table="tweets",
    rows=rows,
    target_fields=[
        "airline_sentiment_confidence",
        "airline",
        "negativereason",
        "tweet_created",
        "text",
        "prediction"
    ]
    )
with DAG(
    dag_id="aero_dag",
    start_date=datetime(2025, 12, 19),
    schedule="*/1 * * * *",
    catchup=False
) as dag:

    t1 = PythonOperator(
        task_id="generate_tweets",
        python_callable=generate_fake_data
    )

    t2 = PythonOperator(
        task_id="predict_tweets",
        python_callable=model_predictions
    )
    t3 = PythonOperator(
        task_id="create_table",
        python_callable=create_db_table
    )
    t4 = PythonOperator(
        task_id="save_to_db",
        python_callable=save_To_db,
    )
    t1 >> t2 >> t3 >> t4