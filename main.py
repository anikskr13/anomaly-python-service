from fastapi import FastAPI
import pickle
import pandas as pd
from pydantic import BaseModel
from typing import List

app=FastAPI()

# Load the trained model
with open('model.pkl', 'rb') as f:
    model = pickle.load(f)

# Define the Transaction Data model
class Transaction(BaseModel):
    amount: float
    hour_of_day: int
    frequency: int
    is_foreign: int

@app.get("/")
def read_root():
    return {"message": "ML service is running!"}

@app.post("/predict")
def predict(transactions: List[Transaction]):
    #convert into dataframe
    data = pd.DataFrame([t.dict() for t in transactions])
    # Make predictions
    predictions = model.predict(data)
    #build response
    response=[]
    for i ,pred in enumerate(predictions):
        response.append({
            "index": i,
            "anomaly":int(pred),
            "status":"ANOMALY" if pred == -1 else "NORMAL"
        })
    
    return {"results":response}