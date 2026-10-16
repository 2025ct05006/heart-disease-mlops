"""CartVista-style churn service, adapted: heart disease risk microservice."""
import logging
import time

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Response
from prometheus_client import Counter, Histogram, generate_latest, CONTENT_TYPE_LATEST
from pydantic import BaseModel, Field

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("heart-service")

MODEL_PATH = "models/final_model.joblib"

app = FastAPI(title="Heart Disease Risk Service", version="1.0")

# ---- Prometheus metrics ----
REQUEST_COUNT = Counter(
    "predict_requests_total", "Total prediction requests", ["outcome"])
REQUEST_LATENCY = Histogram(
    "predict_latency_seconds", "Prediction latency in seconds")

state = {}


class Patient(BaseModel):
    age: int = Field(ge=1, le=120)
    sex: int = Field(ge=0, le=1)
    cp: int = Field(ge=1, le=4)
    trestbps: float = Field(ge=0)
    chol: float = Field(ge=0)
    fbs: int = Field(ge=0, le=1)
    restecg: int = Field(ge=0, le=2)
    thalach: float = Field(ge=0)
    exang: int = Field(ge=0, le=1)
    oldpeak: float = Field(ge=0)
    slope: int = Field(ge=1, le=3)
    ca: int = Field(ge=0, le=3)
    thal: int = Field(ge=3, le=7)


@app.on_event("startup")
def load_model():
    state["model"] = joblib.load(MODEL_PATH)
    log.info("Model loaded from %s", MODEL_PATH)


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": "model" in state}


@app.get("/model-info")
def model_info():
    return {"model_path": MODEL_PATH,
            "model_type": type(state["model"].named_steps["model"]).__name__}


@app.post("/predict")
def predict(patient: Patient):
    if "model" not in state:
        raise HTTPException(503, "model not loaded")
    t0 = time.perf_counter()
    df = pd.DataFrame([patient.model_dump()])
    pred = int(state["model"].predict(df)[0])
    proba = float(state["model"].predict_proba(df)[0][1])
    ms = (time.perf_counter() - t0) * 1000

    REQUEST_LATENCY.observe(ms / 1000)
    REQUEST_COUNT.labels(outcome="disease" if pred else "no_disease").inc()
    log.info("predict pred=%s proba=%.3f latency_ms=%.2f", pred, proba, ms)

    return {"prediction": pred, "risk_probability": round(proba, 4),
            "inference_ms": round(ms, 2)}


@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
