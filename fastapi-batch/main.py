import joblib
from fastapi import FastAPI
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
from typing import List
import numpy as np
from nltk.corpus import stopwords
import nltk
import string

nltk.download('stopwords')
stop_words = set(stopwords.words('english'))

model = joblib.load("/app/models/best_optimized_model.pkl")
embedder = SentenceTransformer("/app/models/best")
import re
import emoji
app = FastAPI()
def clean_text(text):
    text = re.sub(r'<!--.*?-->', '', text, flags=re.DOTALL)
    text = emoji.replace_emoji(text, replace='')
    text = re.sub(r'@\w+', '', text)
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    text = re.sub(r'#\w+', '', text)
    text = text.translate(str.maketrans('', '', string.punctuation))
    text = text.lower()
    words = text.split()
    words = [word for word in words if word not in stop_words]
    cleaned_text = ' '.join(words)
    return cleaned_text
@app.get("/health")
def health_check():
    return {"status": "healthy"}
class PredictRequest(BaseModel):
    text: str
@app.post("/predict")
def  predict(req  : PredictRequest) :
    text = clean_text(req.text)
    embedding = embedder.encode([text])
    predictions = int(model.predict(embedding)[0])
    return {"text" : text , "prediction" : predictions}

    
