"""Tests for the prediction inference module."""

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

SAMPLE_INPUT = {
    "brand": "Sony",
    "rating": 4.5,
    "num_reviews": 15000,
    "battery_hours": 30,
    "connectivity": "Bluetooth",
    "form_factor": "Over-ear",
    "noise_cancellation": "ANC",
    "has_mic": 1,
    "bluetooth_version": 5.0,
    "water_resistant": 0,
    "driver_size_mm": 40.0,
    "charging_type": "USB-C",
    "warranty_years": 1,
}


@model_trained
def test_predict_price_returns_dict():
    from src.predict import predict_price
    result = predict_price(SAMPLE_INPUT)
    assert isinstance(result, dict)
    for key in ["predicted_price", "price_range_low", "price_range_high",
                "price_category", "confidence", "uncertainty_pct"]:
        assert key in result, f"Missing key: {key}"


@model_trained
def test_predict_price_range_valid():
    from src.predict import predict_price
    result = predict_price(SAMPLE_INPUT)
    assert result["price_range_low"] <= result["predicted_price"] <= result["price_range_high"]


@model_trained
def test_predict_price_category_valid():
    from src.predict import predict_price
    result = predict_price(SAMPLE_INPUT)
    assert result["price_category"] in ["Budget", "Mid-range", "Premium", "Ultra-premium"]


@model_trained
def test_predict_confidence_valid():
    from src.predict import predict_price
    result = predict_price(SAMPLE_INPUT)
    assert result["confidence"] in ["High", "Medium", "Low"]


@model_trained
def test_predict_budget_headphone():
    from src.predict import predict_price
    budget_input = {**SAMPLE_INPUT,
                    "brand": "boAt", "battery_hours": 8,
                    "noise_cancellation": "None",
                    "bluetooth_version": 4.1,
                    "rating": 3.9, "num_reviews": 500}
    result = predict_price(budget_input)
    assert result["predicted_price"] > 0


@model_trained
def test_predict_wired_headphone():
    from src.predict import predict_price
    wired = {**SAMPLE_INPUT,
             "connectivity": "Wired",
             "battery_hours": 0,
             "bluetooth_version": 0.0,
             "charging_type": "3.5mm"}
    result = predict_price(wired)
    assert result["predicted_price"] > 0
