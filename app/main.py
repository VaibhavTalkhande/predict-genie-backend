from contextlib import asynccontextmanager
import os
from typing import List
import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from app.xgboost_model import XGBoostPriceModel
from app.schemas import (
    CompetitorProduct, CompetitorPredictItem, CompetitorPredictBatch,
    KaggleProduct, KagglePredictBatch, PredictBatch, PredictItem
)

ARTIFACT_DIR = "app/artifacts"
os.makedirs(ARTIFACT_DIR, exist_ok=True)
# -----------------------
# App + CORS
# -----------------------
origins = [
    "http://localhost:3000",
    "http://127.0.0.1:3000",
    "http://localhost:5173",
    "http://127.0.0.1:5173",
]

model = XGBoostPriceModel()


@asynccontextmanager
async def lifespan(app: FastAPI):
    artifacts_path = "app/artifacts"
    if os.path.exists(os.path.join(artifacts_path, "xg_boost.pkl")):
        try:
            model.load("app/artifacts")
            print(f"✅ Model loaded successfully in '{model.mode}' mode.")
        except Exception as e:
            print(f"⚠️ Could not load saved model: {e}")
    else:
        print("⚠️ No saved model found. Train first with /train.")
    yield


app = FastAPI(title="XGBoost Price Prediction API", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# -----------------------
# Endpoints
# -----------------------

@app.post("/train/json")
def train_from_json(request: List[CompetitorProduct]):
    df = pd.DataFrame([item.dict() for item in request])
    metrics = model.train(df, target_col="optimal_price", mode="competitor")
    if "error" in metrics:
        return {"status": "error", "metrics": metrics}
    model.save()
    return {"status": "trained", "metrics": metrics, "mode": "competitor"}


@app.post("/train/csv")
def train_from_csv(file: UploadFile = File(...)):
    df = pd.read_csv(file.file)
    metrics = model.train(df, mode="kaggle")
    if "error" in metrics:
        return {"status": "error", "metrics": metrics}
    model.save()
    return {"status": "trained", "metrics": metrics, "mode": "kaggle", "file": file.filename}

@app.post("/predict")
def predict_price(data: PredictItem):
    if not model.is_trained:
        raise HTTPException(status_code=409, detail="Model not trained. Train or load artifacts first.")
    df = pd.DataFrame([data.dict()])
    preds = model.predict(df)

    # Always return array
    return {"predicted_price": preds["predicted_price"] if isinstance(preds["predicted_price"], list) else [preds["predicted_price"]]}


@app.post("/predict/batch")
def predict_batch(payload: List[PredictItem]):
    """
    Predict prices for multiple products.
    Always returns array of predicted prices.
    """
    if not model.is_trained:
        raise HTTPException(status_code=409, detail="Model not trained. Train or load artifacts first.")

    # payload is a list of PredictItem
    df = pd.DataFrame([item.dict() for item in payload])
    preds = model.predict(df)

    return {"predicted_price": preds["predicted_price"]}