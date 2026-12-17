"""Tests for the FastAPI backend."""

import os
import sys
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

MODEL_PATH = os.path.join(ROOT, "models", "best_model.pkl")
model_trained = pytest.mark.skipif(
    not os.path.exists(MODEL_PATH),
    reason="Model not trained — run src/train.py first",
)

VALID_PAYLOAD = {
    "brand": "Sony",
    "rating": 4.3,
    "num_reviews": 15000,
    "battery_hours": 30,
    "connectivity": "Bluetooth",
    "form_factor": "Over-ear",
    "noise_cancellation": "ANC",
    "has_mic": True,
    "bluetooth_version": 5.0,
    "water_resistant": False,
    "driver_size_mm": 40.0,
    "charging_type": "USB-C",
    "warranty_years": 1,
}


@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient
    from backend.main import app
    return TestClient(app)


def test_root_endpoint(client):
    r = client.get("/")
    assert r.status_code == 200
    assert "version" in r.json()


def test_health_endpoint(client):
    r = client.get("/health")
    assert r.status_code == 200
    data = r.json()
    assert "status" in data
    assert "model_loaded" in data


@model_trained
def test_predict_endpoint_valid_input(client):
    r = client.post("/predict", json=VALID_PAYLOAD)
    assert r.status_code == 200
    data = r.json()
    for key in ["predicted_price", "price_range_low", "price_range_high",
                "price_category", "confidence"]:
        assert key in data


def test_predict_endpoint_missing_field(client):
    bad = {k: v for k, v in VALID_PAYLOAD.items() if k != "brand"}
    r = client.post("/predict", json=bad)
    assert r.status_code == 422


def test_predict_endpoint_invalid_rating(client):
    bad = {**VALID_PAYLOAD, "rating": 10.0}
    r = client.post("/predict", json=bad)
    assert r.status_code == 422


@model_trained
def test_model_info_endpoint(client):
    r = client.get("/model-info")
    assert r.status_code == 200
    data = r.json()
    assert "r2" in data
    assert "mae" in data


def test_prediction_history_endpoint(client):
    r = client.get("/prediction-history")
    assert r.status_code == 200
    assert isinstance(r.json(), list)


@model_trained
def test_batch_predict_endpoint(client):
    payload = {"records": [VALID_PAYLOAD, VALID_PAYLOAD]}
    r = client.post("/predict/batch", json=payload)
    assert r.status_code == 200
    data = r.json()
    assert data["total"] == 2
    assert len(data["results"]) == 2
