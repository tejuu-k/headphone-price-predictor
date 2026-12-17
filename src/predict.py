"""
Inference module for the Headphone Price Predictor.
Single consistent entry point used by the API, dashboard, and CLI.
"""

import os
import sys
import json
import joblib

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

MODELS_DIR = os.path.join(ROOT, "models")

from src.feature_engineering import (
    add_engineered_features,
    get_engineered_feature_names,
    PREMIUM_BRANDS,
    GAMING_BRANDS,
    BUDGET_BRANDS,
)
from src.preprocessing import get_feature_columns

# ── Lazy-loaded singletons ────────────────────────────────────────────────────
_model = None
_feature_names = None
_metrics = None


def load_pipeline():
    global _model, _feature_names, _metrics

    model_path = os.path.join(MODELS_DIR, "best_model.pkl")
    fn_path = os.path.join(MODELS_DIR, "feature_names.json")
    metrics_path = os.path.join(MODELS_DIR, "model_metrics.json")

    if not os.path.exists(model_path):
        raise FileNotFoundError(
            "Model not found. Run: python src/train.py"
        )

    if _model is None:
        _model = joblib.load(model_path)
        with open(fn_path) as f:
            _feature_names = json.load(f)
        with open(metrics_path) as f:
            _metrics = json.load(f)

    return _model, _feature_names, _metrics


# ── Input preprocessing ───────────────────────────────────────────────────────
def preprocess_input(input_dict: dict, feature_names: list) -> np.ndarray:
    """
    Convert a raw input dict to a 2-D numpy array aligned to feature_names.
    Applies the same feature engineering as training.
    """
    row = {
        "brand": str(input_dict.get("brand", "Unknown")).strip().title(),
        "rating": float(input_dict.get("rating", 4.0)),
        "num_reviews": int(input_dict.get("num_reviews", 1000)),
        "battery_hours": int(input_dict.get("battery_hours", 0)),
        "connectivity": str(input_dict.get("connectivity", "Bluetooth")).strip().title(),
        "form_factor": str(input_dict.get("form_factor", "Over-ear")).strip().title(),
        "noise_cancellation": str(input_dict.get("noise_cancellation", "None")).strip(),
        "has_mic": int(input_dict.get("has_mic", 1)),
        "bluetooth_version": float(input_dict.get("bluetooth_version", 5.0)),
        "water_resistant": int(input_dict.get("water_resistant", 0)),
        "driver_size_mm": float(input_dict.get("driver_size_mm", 40.0)),
        "charging_type": str(input_dict.get("charging_type", "USB-C")).strip().title(),
        "warranty_years": int(input_dict.get("warranty_years", 1)),
    }

    df = pd.DataFrame([row])
    df = add_engineered_features(df)

    fc = get_feature_columns()
    base_num = fc["NUMERIC_FEATURES"]
    base_cat = fc["CATEGORICAL_FEATURES"]
    base_bin = fc["BINARY_FEATURES"]
    eng = get_engineered_feature_names()

    cat_dummies = pd.get_dummies(df[base_cat], drop_first=False, dtype=float)
    X = pd.concat(
        [df[base_num + base_bin + eng].reset_index(drop=True),
         cat_dummies.reset_index(drop=True)],
        axis=1,
    )
    X.columns = [str(c).replace("[", "").replace("]", "").replace("<", "") for c in X.columns]

    # Align to training feature set
    X = X.reindex(columns=feature_names, fill_value=0)
    return X.values


# ── Prediction ────────────────────────────────────────────────────────────────
def predict_price(input_dict: dict) -> dict:
    model, feature_names, metrics = load_pipeline()
    X = preprocess_input(input_dict, feature_names)
    pred = float(model.predict(X)[0])
    pred = max(pred, 100.0)  # floor

    mae = metrics.get("mae", pred * 0.15)
    low = max(0.0, pred - 1.5 * mae)
    high = pred + 1.5 * mae
    uncertainty_pct = (mae / pred * 100) if pred > 0 else 0.0

    if pred < 2000:
        category = "Budget"
    elif pred < 10000:
        category = "Mid-range"
    elif pred < 30000:
        category = "Premium"
    else:
        category = "Ultra-premium"

    ratio = mae / pred if pred > 0 else 1.0
    if ratio < 0.15:
        confidence = "High"
    elif ratio < 0.30:
        confidence = "Medium"
    else:
        confidence = "Low"

    return {
        "predicted_price": round(pred, 2),
        "price_range_low": round(low, 2),
        "price_range_high": round(high, 2),
        "price_category": category,
        "confidence": confidence,
        "uncertainty_pct": round(uncertainty_pct, 1),
    }


# ── Feature contributions ─────────────────────────────────────────────────────
def get_feature_contributions(input_dict: dict, feature_names: list) -> list:
    model, fn, _ = load_pipeline()
    if not hasattr(model, "feature_importances_"):
        return []

    importances = model.feature_importances_
    X = preprocess_input(input_dict, feature_names)
    values = X[0]

    contributions = []
    for feat, imp, val in zip(feature_names, importances, values):
        contributions.append({"feature": feat, "importance": float(imp), "value": float(val)})

    contributions.sort(key=lambda x: x["importance"], reverse=True)
    return contributions[:10]


# ── CLI entry point ───────────────────────────────────────────────────────────
if __name__ == "__main__":
    sample = {
        "brand": "Sony",
        "rating": 4.5,
        "num_reviews": 15000,
        "battery_hours": 30,
        "connectivity": "Bluetooth",
        "form_factor": "Over-ear",
        "noise_cancellation": "ANC",
        "has_mic": True,
        "bluetooth_version": 5.0,
        "water_resistant": False,
        "driver_size_mm": 40,
        "charging_type": "USB-C",
        "warranty_years": 1,
    }
    result = predict_price(sample)
    print("\nSample prediction:")
    for k, v in result.items():
        print(f"  {k}: {v}")
