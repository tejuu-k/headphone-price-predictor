"""
Extended evaluation: trains all three requested models (RF, GB, XGBoost),
evaluates each on the held-out test set, and generates:
  - models/model_comparison.png  — bar chart of MAE / RMSE / R² per model
  - models/actual_vs_predicted.png — scatter for best model (via evaluate.py)
  - models/residuals.png          — residuals for best model
  - models/feature_importance.png — top-20 features for best model
  - models/evaluation_report.json — full metrics
  - models/all_models_report.json — per-model test metrics
"""

import os
import sys
import json
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor

warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

MODELS_DIR = os.path.join(ROOT, "models")
PROCESSED_DIR = os.path.join(ROOT, "data", "processed")


def load_splits():
    train_df = pd.read_csv(os.path.join(PROCESSED_DIR, "train.csv"))
    test_df  = pd.read_csv(os.path.join(PROCESSED_DIR, "test.csv"))
    return train_df, test_df


def evaluate_model(model, X_train, y_train, X_test, y_test, name):
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    mae  = float(mean_absolute_error(y_test, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
    r2   = float(r2_score(y_test, y_pred))
    mask = y_test > 0
    mape = float(np.mean(np.abs((y_test[mask] - y_pred[mask]) / y_test[mask])) * 100) if mask.any() else None
    print(f"  {name:<22}  MAE={mae:>8.1f}  RMSE={rmse:>8.1f}  R2={r2:.4f}")
    return model, y_pred, {"name": name, "mae": mae, "rmse": rmse, "r2": r2, "mape": mape}


def plot_model_comparison(all_metrics: list):
    names  = [m["name"] for m in all_metrics]
    maes   = [m["mae"]  for m in all_metrics]
    rmses  = [m["rmse"] for m in all_metrics]
    r2s    = [m["r2"]   for m in all_metrics]

    x = np.arange(len(names))
    width = 0.25

    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    palette = ["#4C72B0", "#55A868", "#C44E52"]

    axes[0].bar(x, maes, color=palette)
    axes[0].set_xticks(x); axes[0].set_xticklabels(names, rotation=15, ha="right")
    axes[0].set_title("MAE (lower is better)")
    axes[0].set_ylabel("Mean Absolute Error (INR)")
    for i, v in enumerate(maes):
        axes[0].text(i, v + max(maes)*0.01, f"{v:,.0f}", ha='center', fontsize=9)

    axes[1].bar(x, rmses, color=palette)
    axes[1].set_xticks(x); axes[1].set_xticklabels(names, rotation=15, ha="right")
    axes[1].set_title("RMSE (lower is better)")
    axes[1].set_ylabel("Root Mean Squared Error (INR)")
    for i, v in enumerate(rmses):
        axes[1].text(i, v + max(rmses)*0.01, f"{v:,.0f}", ha='center', fontsize=9)

    axes[2].bar(x, r2s, color=palette)
    axes[2].set_xticks(x); axes[2].set_xticklabels(names, rotation=15, ha="right")
    axes[2].set_title("R² (higher is better)")
    axes[2].set_ylabel("R² Score")
    axes[2].set_ylim(0, 1)
    for i, v in enumerate(r2s):
        axes[2].text(i, v + 0.01, f"{v:.4f}", ha='center', fontsize=9)

    fig.suptitle("Model Comparison on Held-Out Test Set", fontsize=13, fontweight="bold")
    fig.tight_layout()
    out = os.path.join(MODELS_DIR, "model_comparison.png")
    fig.savefig(out, dpi=130)
    plt.close(fig)
    print(f"Saved {out}")


def plot_all_actual_vs_predicted(models_preds: list, y_test):
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for ax, (name, y_pred, r2) in zip(axes, models_preds):
        ax.scatter(y_test, y_pred, alpha=0.5, edgecolors="k", linewidths=0.2, s=25,
                   color={"Random Forest": "#4C72B0",
                           "Gradient Boosting": "#55A868",
                           "XGBoost": "#C44E52"}[name])
        lims = [min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())]
        ax.plot(lims, lims, "r--", linewidth=1.5)
        ax.set_xlabel("Actual Price (INR)")
        ax.set_ylabel("Predicted Price (INR)")
        ax.set_title(f"{name}\nR²={r2:.4f}")
    fig.suptitle("Actual vs Predicted — All Three Models", fontsize=13, fontweight="bold")
    fig.tight_layout()
    out = os.path.join(MODELS_DIR, "all_actual_vs_predicted.png")
    fig.savefig(out, dpi=130)
    plt.close(fig)
    print(f"Saved {out}")


def main():
    from src.train import prepare_features

    os.makedirs(MODELS_DIR, exist_ok=True)

    train_df, test_df = load_splits()
    X_train, y_train, feature_names = prepare_features(train_df)
    X_test,  y_test,  _             = prepare_features(test_df)
    X_test = X_test.reindex(columns=feature_names, fill_value=0)

    print("\n── Model Evaluation on Held-Out Test Set ───────────────────────")

    models_cfg = [
        ("Random Forest",     RandomForestRegressor(n_estimators=200, max_depth=None,
                                                     min_samples_leaf=2, random_state=42, n_jobs=-1)),
        ("Gradient Boosting", GradientBoostingRegressor(n_estimators=300, learning_rate=0.05,
                                                         max_depth=5, subsample=0.8, random_state=42)),
        ("XGBoost",           XGBRegressor(n_estimators=300, learning_rate=0.05, max_depth=6,
                                            subsample=0.8, colsample_bytree=0.8, random_state=42,
                                            verbosity=0, n_jobs=-1)),
    ]

    all_metrics   = []
    all_preds     = []  # (name, y_pred, r2)
    trained_models = {}

    for name, model in models_cfg:
        fitted, y_pred, metrics = evaluate_model(model, X_train, y_train, X_test, y_test, name)
        all_metrics.append(metrics)
        all_preds.append((name, y_pred, metrics["r2"]))
        trained_models[name] = fitted

    # Save per-model report
    with open(os.path.join(MODELS_DIR, "all_models_report.json"), "w") as f:
        json.dump(all_metrics, f, indent=2)
    print(f"\nSaved all_models_report.json")

    # Best model by test R²
    best = max(all_metrics, key=lambda m: m["r2"])
    best_model = trained_models[best["name"]]
    print(f"\nBest model: {best['name']}  (R²={best['r2']:.4f}, MAE={best['mae']:.1f}, RMSE={best['rmse']:.1f})")

    # Overwrite best_model.pkl and model_metrics.json with the test-set winner
    import joblib
    joblib.dump(best_model, os.path.join(MODELS_DIR, "best_model.pkl"))
    best_metrics_out = {
        "mae":        best["mae"],
        "mse":        best["rmse"] ** 2,
        "rmse":       best["rmse"],
        "r2":         best["r2"],
        "mape":       best["mape"],
        "model_name": best["name"],
    }
    with open(os.path.join(MODELS_DIR, "model_metrics.json"), "w") as f:
        json.dump(best_metrics_out, f, indent=2)
    print(f"Saved best model ({best['name']}) to models/best_model.pkl and model_metrics.json")

    # Plots
    plot_model_comparison(all_metrics)
    plot_all_actual_vs_predicted(all_preds, y_test)

    # Also run the standard per-best-model evaluate.py plots
    from src.evaluate import generate_evaluation_report
    print("\nGenerating detailed plots for best model...")
    generate_evaluation_report()

    print("\nAll evaluation artefacts saved to models/")
    return all_metrics, best


if __name__ == "__main__":
    main()
