"""
Data preprocessing pipeline for the Headphone Price Predictor.
All preprocessing is fitted on training data only to prevent leakage.
"""

import os
import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OrdinalEncoder
from sklearn.impute import SimpleImputer

# ── Paths ────────────────────────────────────────────────────────────────────
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DATA_PATH = os.path.join(ROOT, "data", "raw", "headphones.csv")
PROCESSED_DIR = os.path.join(ROOT, "data", "processed")


# ── Feature definitions ───────────────────────────────────────────────────────
def get_feature_columns() -> dict:
    """Return feature groupings. TARGET is never included in feature lists."""
    return {
        "NUMERIC_FEATURES": [
            "rating",
            "num_reviews",
            "battery_hours",
            "bluetooth_version",
            "driver_size_mm",
            "warranty_years",
        ],
        "CATEGORICAL_FEATURES": [
            "brand",
            "connectivity",
            "form_factor",
            "noise_cancellation",
            "charging_type",
        ],
        "BINARY_FEATURES": ["has_mic", "water_resistant"],
        "TARGET": "price_inr",
    }


# ── Data loading ──────────────────────────────────────────────────────────────
def load_raw_data(path: str = RAW_DATA_PATH) -> pd.DataFrame:
    """Load the raw CSV dataset."""
    df = pd.read_csv(path)
    print(f"Loaded {len(df)} rows, {df.shape[1]} columns from {path}")
    return df


# ── Cleaning ──────────────────────────────────────────────────────────────────
def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean the raw dataset:
    - Remove duplicates
    - Drop invalid prices
    - Standardise categoricals
    - Clip numeric outliers
    """
    df = df.copy()

    # Remove exact duplicates
    before = len(df)
    df = df.drop_duplicates()
    print(f"Removed {before - len(df)} duplicate rows.")

    # Drop rows with missing or non-positive prices
    df = df.dropna(subset=["price_inr"])
    df = df[df["price_inr"] > 0]

    # Fill noise_cancellation NaN before string conversion: NaN means no NC
    if "noise_cancellation" in df.columns:
        df["noise_cancellation"] = df["noise_cancellation"].fillna("None")

    # Standardise string columns
    for col in ["brand", "connectivity", "form_factor", "noise_cancellation", "charging_type"]:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip().str.title()

    # Normalise known variants
    df["connectivity"] = df["connectivity"].replace({"Bluetooth": "Bluetooth", "Wired": "Wired", "Both": "Both"})
    df["form_factor"] = df["form_factor"].replace({"In-Ear": "In-ear", "On-Ear": "On-ear", "Over-Ear": "Over-ear"})
    df["noise_cancellation"] = df["noise_cancellation"].replace({"None": "None", "Anc": "ANC", "Enc": "ENC"})

    # Boolean columns → int (0/1)
    for col in ["has_mic", "water_resistant"]:
        if col in df.columns:
            df[col] = df[col].map(
                {True: 1, False: 0, "True": 1, "False": 0, "Yes": 1, "No": 0, 1: 1, 0: 0}
            ).fillna(0).astype(int)

    # Clip numeric outliers
    df["battery_hours"] = df["battery_hours"].clip(0, 500)
    df["rating"] = df["rating"].clip(1.0, 5.0)
    df["bluetooth_version"] = df["bluetooth_version"].clip(0.0, 6.0)
    df["driver_size_mm"] = df["driver_size_mm"].clip(0.0, 100.0)
    df["num_reviews"] = df["num_reviews"].clip(0, None)
    df["warranty_years"] = df["warranty_years"].clip(0, 5)

    print(f"Clean dataset: {len(df)} rows remaining.")
    return df


# ── Preprocessor ─────────────────────────────────────────────────────────────
def build_preprocessor(X_train: pd.DataFrame) -> ColumnTransformer:
    """
    Build and fit a ColumnTransformer on training data.
    Numeric  → median imputation + standard scaling
    Categorical → most-frequent imputation + ordinal encoding
    Binary   → most-frequent imputation (kept as 0/1 int)
    """
    fc = get_feature_columns()
    num_features = [c for c in fc["NUMERIC_FEATURES"] if c in X_train.columns]
    cat_features = [c for c in fc["CATEGORICAL_FEATURES"] if c in X_train.columns]
    bin_features = [c for c in fc["BINARY_FEATURES"] if c in X_train.columns]

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)),
    ])

    binary_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, num_features),
            ("cat", categorical_pipeline, cat_features),
            ("bin", binary_pipeline, bin_features),
        ],
        remainder="drop",
    )

    preprocessor.fit(X_train)
    return preprocessor


# ── Train / test split ────────────────────────────────────────────────────────
def split_data(df: pd.DataFrame):
    """
    Split into train/test (80/20), save processed CSVs,
    and return (X_train, X_test, y_train, y_test).
    """
    from sklearn.model_selection import train_test_split

    fc = get_feature_columns()
    target = fc["TARGET"]
    feature_cols = fc["NUMERIC_FEATURES"] + fc["CATEGORICAL_FEATURES"] + fc["BINARY_FEATURES"]
    feature_cols = [c for c in feature_cols if c in df.columns]

    X = df[feature_cols]
    y = df[target]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    os.makedirs(PROCESSED_DIR, exist_ok=True)
    train_df = X_train.copy()
    train_df[target] = y_train
    test_df = X_test.copy()
    test_df[target] = y_test

    train_df.to_csv(os.path.join(PROCESSED_DIR, "train.csv"), index=False)
    test_df.to_csv(os.path.join(PROCESSED_DIR, "test.csv"), index=False)
    print(f"Saved train ({len(train_df)}) and test ({len(test_df)}) splits to {PROCESSED_DIR}")

    return X_train, X_test, y_train, y_test


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    df = load_raw_data()
    df = clean_data(df)
    X_train, X_test, y_train, y_test = split_data(df)
    print("\nFeature columns:", get_feature_columns())
    print(f"Train shape: {X_train.shape}, Test shape: {X_test.shape}")
    print(f"Price range (INR): {y_train.min():.0f} - {y_train.max():.0f}")
