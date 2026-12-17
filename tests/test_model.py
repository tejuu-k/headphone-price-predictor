"""Tests for trained model artifacts (run after training)."""

import os
import sys
import json
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

MODELS_DIR = os.path.join(ROOT, "models")
MODEL_PATH = os.path.join(MODELS_DIR, "best_model.pkl")
model_trained = pytest.mark.skipif(
    not os.path.exists(MODEL_PATH),
    reason="Model not trained yet — run src/train.py first",
)


@model_trained
def test_model_file_exists():
    assert os.path.exists(MODEL_PATH)


@model_trained
def test_feature_names_file_exists():
    assert os.path.exists(os.path.join(MODELS_DIR, "feature_names.json"))


@model_trained
def test_model_metrics_file_exists():
    assert os.path.exists(os.path.join(MODELS_DIR, "model_metrics.json"))


@model_trained
def test_model_loads_successfully():
    import joblib
    model = joblib.load(MODEL_PATH)
    assert hasattr(model, "predict")


@model_trained
def test_model_metrics_are_real():
    with open(os.path.join(MODELS_DIR, "model_metrics.json")) as f:
        metrics = json.load(f)
    assert 0 < metrics["r2"] < 1, "R² must be between 0 and 1"
    assert metrics["mae"] > 0
    assert metrics["rmse"] > 0


@model_trained
def test_model_prediction_returns_positive():
    import joblib
    import numpy as np
    import pandas as pd
    from src.predict import preprocess_input

    model = joblib.load(MODEL_PATH)
    with open(os.path.join(MODELS_DIR, "feature_names.json")) as f:
        feature_names = json.load(f)

    sample = {
        "brand": "Sony", "rating": 4.3, "num_reviews": 15000,
        "battery_hours": 30, "connectivity": "Bluetooth",
        "form_factor": "Over-ear", "noise_cancellation": "ANC",
        "has_mic": 1, "bluetooth_version": 5.0, "water_resistant": 0,
        "driver_size_mm": 40.0, "charging_type": "USB-C", "warranty_years": 1,
    }
    X = preprocess_input(sample, feature_names)
    pred = model.predict(X)[0]
    assert pred > 0, "Predicted price must be positive"


@model_trained
def test_no_target_leakage_in_features():
    with open(os.path.join(MODELS_DIR, "feature_names.json")) as f:
        feature_names = json.load(f)
    assert "price_inr" not in feature_names, "Target must not be in features!"
