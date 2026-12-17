"""
Evaluation and visualisation for the trained Headphone Price Predictor model.
Run after training to generate plots and a full report.
"""

import os
import sys
import json
import joblib

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

MODELS_DIR = os.path.join(ROOT, "models")
PROCESSED_DIR = os.path.join(ROOT, "data", "processed")


def load_model_and_data():
    model_path = os.path.join(MODELS_DIR, "best_model.pkl")
    fn_path = os.path.join(MODELS_DIR, "feature_names.json")

    if not os.path.exists(model_path):
        raise FileNotFoundError("Model not found. Run src/train.py first.")

    model = joblib.load(model_path)
    with open(fn_path) as f:
        feature_names = json.load(f)

    test_df = pd.read_csv(os.path.join(PROCESSED_DIR, "test.csv"))
    return model, feature_names, test_df


def compute_feature_importance(model, feature_names: list) -> pd.DataFrame:
    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
        fi_df = pd.DataFrame({"feature": feature_names, "importance": importances})
        fi_df = fi_df.sort_values("importance", ascending=False).reset_index(drop=True)
        return fi_df
    elif hasattr(model, "coef_"):
        fi_df = pd.DataFrame({"feature": feature_names, "importance": np.abs(model.coef_)})
        fi_df = fi_df.sort_values("importance", ascending=False).reset_index(drop=True)
        return fi_df
    return pd.DataFrame({"feature": feature_names, "importance": [0.0] * len(feature_names)})


def generate_evaluation_report():
    from src.train import prepare_features

    model, feature_names, test_df = load_model_and_data()
    X_test, y_test, _ = prepare_features(test_df)
    X_test = X_test.reindex(columns=feature_names, fill_value=0)

    y_pred = model.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)
    mask = y_test > 0
    mape = np.mean(np.abs((y_test[mask] - y_pred[mask]) / y_test[mask])) * 100 if mask.any() else None

    os.makedirs(MODELS_DIR, exist_ok=True)

    # ── Actual vs Predicted ────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(y_test, y_pred, alpha=0.6, edgecolors="k", linewidths=0.3, color="#4C72B0")
    lims = [min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())]
    ax.plot(lims, lims, "r--", linewidth=1.5, label="Perfect prediction")
    ax.set_xlabel("Actual Price (₹)")
    ax.set_ylabel("Predicted Price (₹)")
    ax.set_title(f"Actual vs Predicted Price  |  R² = {r2:.4f}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(MODELS_DIR, "actual_vs_predicted.png"), dpi=120)
    plt.close(fig)

    # ── Residuals ─────────────────────────────────────────────────────────
    residuals = y_test.values - y_pred
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].scatter(y_pred, residuals, alpha=0.5, color="#55A868")
    axes[0].axhline(0, color="red", linestyle="--")
    axes[0].set_xlabel("Predicted Price (₹)")
    axes[0].set_ylabel("Residual (₹)")
    axes[0].set_title("Residuals vs Predicted")
    sns.histplot(residuals, kde=True, ax=axes[1], color="#55A868")
    axes[1].axvline(0, color="red", linestyle="--")
    axes[1].set_title("Residual Distribution")
    fig.tight_layout()
    fig.savefig(os.path.join(MODELS_DIR, "residuals.png"), dpi=120)
    plt.close(fig)

    # ── Feature importance ─────────────────────────────────────────────────
    fi_df = compute_feature_importance(model, feature_names)
    top20 = fi_df.head(20)
    fig, ax = plt.subplots(figsize=(10, 7))
    bars = ax.barh(top20["feature"][::-1], top20["importance"][::-1], color="#C44E52")
    ax.set_xlabel("Importance")
    ax.set_title("Top 20 Feature Importances")
    fig.tight_layout()
    fig.savefig(os.path.join(MODELS_DIR, "feature_importance.png"), dpi=120)
    plt.close(fig)

    # ── Save report ────────────────────────────────────────────────────────
    report = {
        "mae": float(mae),
        "rmse": float(rmse),
        "r2": float(r2),
        "mape": float(mape) if mape is not None else None,
        "n_test_samples": int(len(y_test)),
        "feature_count": len(feature_names),
    }
    with open(os.path.join(MODELS_DIR, "evaluation_report.json"), "w") as f:
        json.dump(report, f, indent=2)

    print("\n-- Evaluation Report -------------------------------------------")
    for k, v in report.items():
        print(f"  {k}: {v}")
    print(f"\nPlots saved to {MODELS_DIR}/")
    return report


if __name__ == "__main__":
    generate_evaluation_report()
