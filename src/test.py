import requests
import random
from datetime import *
from table import tweets_table , engine

def generate_fake_data() :
    response = requests.get("http://localhost:8001/batch" , 
                            params={"batch_size": random.choice([5 , 7 , 2, 4, 8 , 10])})
    # print(response.text)
    response = response.json()
    return response
def model_predictions() :
    data =  generate_fake_data()
    predictions = []
    print(type(data))
    for i in data :
        print([i['text']])
        text = i['text']
        response = requests.post("http://localhost:8000/predict" , 
                                json={"text":text})
        response = response.json()
        i['prediction'] = response['prediction']
    return data
def insert_to_pstgres() :
    data = model_predictions()
    with engine.connect() as conn:
        for tweet in data:
        
            row = {
                "airline_sentiment_confidence": tweet.get("airline_sentiment_confidence", 0.0),
                "airline": tweet.get("airline", ""),
                "negativereason": tweet.get("negativereason", None),
                "tweet_created": tweet.get("tweet_created", datetime.utcnow()),
                "text": tweet.get("text", ""),
                "prediction": tweet.get("prediction", 0)
            }
            # 3️⃣ Insert row
            conn.execute(tweets_table.insert().values(**row))
        conn.commit()
    print(f"{len(data)} tweets inserted successfully!")
if __name__ == "__main__" :
    insert_to_pstgres()