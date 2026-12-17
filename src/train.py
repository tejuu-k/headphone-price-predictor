"""
Model training pipeline for the Headphone Price Predictor.
Trains 5 models, selects the best by cross-validation R², evaluates on holdout.
Reports actual metrics — nothing is hardcoded.
"""

import os
import sys
import json
import warnings
import joblib

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import cross_val_score, KFold
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor

warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

PROCESSED_DIR = os.path.join(ROOT, "data", "processed")
MODELS_DIR = os.path.join(ROOT, "models")

from src.preprocessing import get_feature_columns
from src.feature_engineering import add_engineered_features, get_engineered_feature_names


# ── Feature preparation ───────────────────────────────────────────────────────
def load_data():
    train_path = os.path.join(PROCESSED_DIR, "train.csv")
    test_path = os.path.join(PROCESSED_DIR, "test.csv")
    if not os.path.exists(train_path):
        raise FileNotFoundError(
            "Processed data not found. Run: python src/preprocessing.py first."
        )
    return pd.read_csv(train_path), pd.read_csv(test_path)


def prepare_features(df: pd.DataFrame):
    """
    Apply feature engineering, one-hot encode categoricals,
    return (X, y, feature_names). Price is never in X.
    """
    fc = get_feature_columns()
    target = fc["TARGET"]

    df = add_engineered_features(df)

    base_num = [c for c in fc["NUMERIC_FEATURES"] if c in df.columns]
    base_cat = [c for c in fc["CATEGORICAL_FEATURES"] if c in df.columns]
    base_bin = [c for c in fc["BINARY_FEATURES"] if c in df.columns]
    eng = [c for c in get_engineered_feature_names() if c in df.columns]

    cat_dummies = pd.get_dummies(df[base_cat], drop_first=False, dtype=float)
    X = pd.concat(
        [df[base_num + base_bin + eng].reset_index(drop=True),
         cat_dummies.reset_index(drop=True)],
        axis=1,
    )

    # Sanitise column names for XGBoost
    X.columns = [str(c).replace("[", "").replace("]", "").replace("<", "") for c in X.columns]

    y = df[target]
    return X, y, list(X.columns)


# ── Training ──────────────────────────────────────────────────────────────────
def train_models(X_train: pd.DataFrame, y_train: pd.Series) -> dict:
    kf = KFold(n_splits=5, shuffle=True, random_state=42)

    models = {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(max_depth=8, random_state=42),
        "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
        "Gradient Boosting": GradientBoostingRegressor(n_estimators=200, learning_rate=0.05, random_state=42),
        "XGBoost": XGBRegressor(n_estimators=200, learning_rate=0.05, random_state=42,
                                verbosity=0, n_jobs=-1),
    }

    results = {}
    print("\n-- Cross-Validation Results (5-fold) --------------------------")
    print(f"{'Model':<25} {'CV R2':>8} {'CV RMSE':>12}")
    print("-" * 50)

    for name, model in models.items():
        cv_r2 = cross_val_score(model, X_train, y_train, cv=kf, scoring="r2")
        cv_neg_mse = cross_val_score(model, X_train, y_train, cv=kf, scoring="neg_mean_squared_error")
        cv_rmse = np.sqrt(-cv_neg_mse)

        # Fit on full training set
        model.fit(X_train, y_train)

        results[name] = {
            "model": model,
            "cv_r2": float(cv_r2.mean()),
            "cv_r2_std": float(cv_r2.std()),
            "cv_rmse": float(cv_rmse.mean()),
        }
        print(f"{name:<25} {cv_r2.mean():>8.4f} {cv_rmse.mean():>12.2f}")

    return results


def select_best_model(results: dict):
    best_name = max(results, key=lambda k: results[k]["cv_r2"])
    print(f"\nBest model: {best_name} (CV R² = {results[best_name]['cv_r2']:.4f})")
    return best_name, results[best_name]["model"]


# ── Evaluation ────────────────────────────────────────────────────────────────
def evaluate_on_test(model, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    y_pred = model.predict(X_test)
    mae = float(mean_absolute_error(y_test, y_pred))
    mse = float(mean_squared_error(y_test, y_pred))
    rmse = float(np.sqrt(mse))
    r2 = float(r2_score(y_test, y_pred))
    # MAPE — skip zero-price rows (shouldn't exist after cleaning)
    mask = y_test > 0
    mape = float(np.mean(np.abs((y_test[mask] - y_pred[mask]) / y_test[mask])) * 100) if mask.any() else None

    metrics = {"mae": mae, "mse": mse, "rmse": rmse, "r2": r2, "mape": mape}
    print("\n-- Holdout Test Metrics ----------------------------------------")
    for k, v in metrics.items():
        if v is not None:
            print(f"  {k.upper():<6}: {v:.4f}")
    return metrics


# ── Saving ────────────────────────────────────────────────────────────────────
def save_artifacts(best_model, feature_names: list, test_metrics: dict,
                   all_results: dict, best_name: str):
    os.makedirs(MODELS_DIR, exist_ok=True)

    # Model
    joblib.dump(best_model, os.path.join(MODELS_DIR, "best_model.pkl"))

    # Feature names
    with open(os.path.join(MODELS_DIR, "feature_names.json"), "w") as f:
        json.dump(feature_names, f, indent=2)

    # Metrics
    metrics_out = {**test_metrics, "model_name": best_name}
    with open(os.path.join(MODELS_DIR, "model_metrics.json"), "w") as f:
        json.dump(metrics_out, f, indent=2)

    # Comparison CSV
    comparison = []
    for name, res in all_results.items():
        comparison.append({
            "model": name,
            "cv_r2": res["cv_r2"],
            "cv_r2_std": res["cv_r2_std"],
            "cv_rmse": res["cv_rmse"],
        })
    pd.DataFrame(comparison).to_csv(os.path.join(MODELS_DIR, "model_comparison.csv"), index=False)

    print(f"\nArtifacts saved to {MODELS_DIR}/")


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    # Ensure preprocessing has run
    if not os.path.exists(os.path.join(PROCESSED_DIR, "train.csv")):
        print("Processed data not found — running preprocessing first...")
        from src.preprocessing import load_raw_data, clean_data, split_data
        df = load_raw_data()
        df = clean_data(df)
        split_data(df)

    train_df, test_df = load_data()

    X_train, y_train, feature_names = prepare_features(train_df)
    X_test, y_test, _ = prepare_features(test_df)

    # Align columns (test may have fewer dummies if some categories only in train)
    X_test = X_test.reindex(columns=feature_names, fill_value=0)

    results = train_models(X_train, y_train)
    best_name, best_model = select_best_model(results)
    test_metrics = evaluate_on_test(best_model, X_test, y_test)
    save_artifacts(best_model, feature_names, test_metrics, results, best_name)
    print("\nTraining complete.")


if __name__ == "__main__":
    main()
