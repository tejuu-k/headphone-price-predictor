"""Tests for data preprocessing."""

import os
import sys
import pytest
import pandas as pd
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.preprocessing import load_raw_data, clean_data, get_feature_columns


def test_load_raw_data_returns_dataframe():
    df = load_raw_data()
    assert isinstance(df, pd.DataFrame)
    assert len(df) > 400


def test_clean_data_removes_duplicates():
    df = load_raw_data()
    df_dup = pd.concat([df, df.head(10)], ignore_index=True)
    cleaned = clean_data(df_dup)
    assert len(cleaned) == len(clean_data(df))


def test_clean_data_removes_negative_prices():
    df = load_raw_data()
    df_bad = df.copy()
    df_bad.loc[0, "price_inr"] = -500
    cleaned = clean_data(df_bad)
    assert (cleaned["price_inr"] > 0).all()


def test_clean_data_clips_battery():
    df = load_raw_data()
    df_bad = df.copy()
    df_bad.loc[0, "battery_hours"] = 9999
    cleaned = clean_data(df_bad)
    assert cleaned["battery_hours"].max() <= 500


def test_get_feature_columns_returns_all_keys():
    fc = get_feature_columns()
    assert "NUMERIC_FEATURES" in fc
    assert "CATEGORICAL_FEATURES" in fc
    assert "BINARY_FEATURES" in fc
    assert "TARGET" in fc


def test_target_not_in_features():
    fc = get_feature_columns()
    target = fc["TARGET"]
    all_features = fc["NUMERIC_FEATURES"] + fc["CATEGORICAL_FEATURES"] + fc["BINARY_FEATURES"]
    assert target not in all_features, "TARGET must not appear in feature lists (target leakage!)"


def test_split_data_proportions():
    from src.preprocessing import split_data
    df = clean_data(load_raw_data())
    X_train, X_test, y_train, y_test = split_data(df)
    total = len(X_train) + len(X_test)
    test_ratio = len(X_test) / total
    assert 0.18 <= test_ratio <= 0.22, f"Expected ~20% test split, got {test_ratio:.2%}"


def test_no_nan_in_target_after_clean():
    df = clean_data(load_raw_data())
    assert df["price_inr"].isnull().sum() == 0
