from fastapi import FastAPI
from pydantic import BaseModel
import pickle
import numpy as np

app = FastAPI(title="Fraud Detection API") [cite: 313]

# Ładowanie modelu przy starcie
model = pickle.load(open('fraud_model.pkl', 'rb')) [cite: 314, 315]

class Transaction(BaseModel): [cite: 316]
    amount: float [cite: 317]
    is_electronics: int [cite: 318]
    tx_per_minute: int [cite: 319]

@app.post("/score") [cite: 320]
def score(tx: Transaction): [cite: 321]
    X = np.array([[tx.amount, tx.is_electronics, tx.tx_per_minute]]) [cite: 324]
    proba = model.predict_proba(X)[0, 1] [cite: 325, 336]
    return {
        "is_fraud": bool(proba >= 0.5), [cite: 327]
        "fraud_probability": round(float(proba), 4) [cite: 328]
    }

@app.get("/health") [cite: 329]
def health(): [cite: 330]
    return {"status": "ok"} [cite: 331]
