"""
FastAPI backend for the Headphone Price Predictor.
Run: uvicorn backend.main:app --reload --port 8000
"""

import os
import sys
import json
import logging
from datetime import datetime
from typing import List

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import uvicorn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from backend.schemas import (
    HeadphoneInput, PredictionResponse,
    BatchPredictionRequest, BatchPredictionResponse,
    ModelInfo, HealthResponse,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Headphone Price Predictor API",
    description=(
        "Predict the market price of a headphone from its specifications. "
        "Returns predicted price, confidence range, price category, and feature contributions."
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

MODELS_DIR = os.path.join(ROOT, "models")
_model_loaded = False
_feature_names = []


@app.on_event("startup")
async def startup_event():
    global _model_loaded, _feature_names
    try:
        from src.predict import load_pipeline
        _, fn, _ = load_pipeline()
        _feature_names = fn
        _model_loaded = True
        logger.info("Model loaded successfully on startup.")
    except Exception as e:
        logger.warning(f"Model not loaded on startup: {e}")
        _model_loaded = False


# ── Root ──────────────────────────────────────────────────────────────────────
@app.get("/", tags=["General"])
def root():
    return {
        "message": "Headphone Price Predictor API",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/health",
    }


# ── Health ────────────────────────────────────────────────────────────────────
@app.get("/health", response_model=HealthResponse, tags=["General"])
def health():
    model_ok = os.path.exists(os.path.join(MODELS_DIR, "best_model.pkl"))
    return HealthResponse(
        status="healthy" if model_ok else "degraded",
        model_loaded=model_ok,
        timestamp=datetime.utcnow().isoformat(),
    )


# ── Single prediction ─────────────────────────────────────────────────────────
@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
def predict(payload: HeadphoneInput):
    from src.predict import predict_price, get_feature_contributions, load_pipeline

    if not os.path.exists(os.path.join(MODELS_DIR, "best_model.pkl")):
        raise HTTPException(status_code=503, detail="Model not available. Train the model first.")

    input_dict = payload.model_dump()
    # Normalise bool fields to int
    input_dict["has_mic"] = int(input_dict["has_mic"])
    input_dict["water_resistant"] = int(input_dict["water_resistant"])

    try:
        result = predict_price(input_dict)
        _, feature_names, _ = load_pipeline()
        top_features = get_feature_contributions(input_dict, feature_names)

        from src.monitoring import log_prediction
        log_prediction(input_dict, result)

        return PredictionResponse(**result, top_features=top_features)

    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:
        logger.error(f"Prediction error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")


# ── Batch prediction ──────────────────────────────────────────────────────────
@app.post("/predict/batch", response_model=BatchPredictionResponse, tags=["Prediction"])
def predict_batch(payload: BatchPredictionRequest):
    from src.predict import predict_price, get_feature_contributions, load_pipeline
    from src.monitoring import log_prediction

    if not os.path.exists(os.path.join(MODELS_DIR, "best_model.pkl")):
        raise HTTPException(status_code=503, detail="Model not available.")

    _, feature_names, _ = load_pipeline()
    results = []
    failed = 0

    for record in payload.records:
        input_dict = record.model_dump()
        input_dict["has_mic"] = int(input_dict["has_mic"])
        input_dict["water_resistant"] = int(input_dict["water_resistant"])
        try:
            pred = predict_price(input_dict)
            top = get_feature_contributions(input_dict, feature_names)
            log_prediction(input_dict, pred)
            results.append({"input": input_dict, "prediction": pred, "top_features": top, "status": "ok"})
        except Exception as e:
            failed += 1
            results.append({"input": input_dict, "error": str(e), "status": "failed"})

    return BatchPredictionResponse(
        total=len(payload.records),
        successful=len(payload.records) - failed,
        failed=failed,
        results=results,
    )


# ── Model info ────────────────────────────────────────────────────────────────
@app.get("/model-info", response_model=ModelInfo, tags=["Model"])
def model_info():
    metrics_path = os.path.join(MODELS_DIR, "model_metrics.json")
    if not os.path.exists(metrics_path):
        raise HTTPException(status_code=503, detail="Model metrics not found. Train the model first.")
    with open(metrics_path) as f:
        metrics = json.load(f)

    fn_path = os.path.join(MODELS_DIR, "feature_names.json")
    feature_count = None
    if os.path.exists(fn_path):
        with open(fn_path) as f:
            feature_count = len(json.load(f))

    return ModelInfo(
        model_name=metrics.get("model_name", "Unknown"),
        mae=metrics["mae"],
        mse=metrics.get("mse"),
        rmse=metrics["rmse"],
        r2=metrics["r2"],
        mape=metrics.get("mape"),
        feature_count=feature_count,
    )


# ── Prediction history ────────────────────────────────────────────────────────
@app.get("/prediction-history", tags=["Monitoring"])
def prediction_history(limit: int = 50):
    from src.monitoring import get_prediction_history
    return get_prediction_history(limit=limit)


# ── Monitoring stats ──────────────────────────────────────────────────────────
@app.get("/monitoring-stats", tags=["Monitoring"])
def monitoring_stats():
    from src.monitoring import get_monitoring_stats
    return get_monitoring_stats()


if __name__ == "__main__":
    uvicorn.run("backend.main:app", host="0.0.0.0", port=8000, reload=True)
