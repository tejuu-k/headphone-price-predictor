"""
Feature engineering for the Headphone Price Predictor.
All features derived from non-price input columns only — no target leakage.
"""

import os
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

PREMIUM_BRANDS = {
    "Sony", "Bose", "Sennheiser", "Beats", "Apple", "Beyerdynamic",
    "Shure", "Focal", "Audio-Technica", "Jabra", "Plantronics",
    "Marshall", "V-Moda", "Meze Audio", "Hifiman", "Audeze",
}
GAMING_BRANDS = {"Hyperx", "Razer", "Steelseries", "Corsair", "Logitech"}
BUDGET_BRANDS = {"Boat", "Zebronics", "Ptron", "Mivi", "Noise", "Portronics"}


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add derived features that do NOT use price_inr or any price-derived column.
    Safe to call on both training and inference data.
    """
    df = df.copy()

    brand_norm = df["brand"].astype(str).str.strip().str.title()

    df["is_wireless"] = (df["connectivity"].astype(str).str.strip().str.lower() == "bluetooth").astype(int)
    df["is_anc"] = (df["noise_cancellation"].astype(str).str.upper().str.strip() == "ANC").astype(int)
    df["is_enc"] = (df["noise_cancellation"].astype(str).str.upper().str.strip() == "ENC").astype(int)
    df["is_premium_brand"] = brand_norm.isin(PREMIUM_BRANDS).astype(int)
    df["is_gaming"] = brand_norm.isin(GAMING_BRANDS).astype(int)
    df["is_budget_brand"] = brand_norm.isin(BUDGET_BRANDS).astype(int)
    df["is_usb_c"] = (df["charging_type"].astype(str).str.strip().str.upper() == "USB-C").astype(int)

    batt = df["battery_hours"].fillna(0)
    df["battery_tier"] = pd.cut(
        batt,
        bins=[-1, 0, 20, 50, 100, 10000],
        labels=[0, 1, 2, 3, 4],
    ).astype(int)

    df["review_log"] = np.log1p(df["num_reviews"].fillna(0))

    return df


def get_engineered_feature_names() -> list:
    return [
        "is_wireless", "is_anc", "is_enc",
        "is_premium_brand", "is_gaming", "is_budget_brand",
        "is_usb_c", "battery_tier", "review_log",
    ]


if __name__ == "__main__":
    from src.preprocessing import load_raw_data, clean_data

    df = load_raw_data()
    df = clean_data(df)
    df = add_engineered_features(df)
    print(f"After feature engineering: {df.shape}")
    print("New columns:", get_engineered_feature_names())
    print(df[get_engineered_feature_names()].describe())
