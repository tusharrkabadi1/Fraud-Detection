import os
import json

import numpy as np
import pandas as pd

from src.config import (
    RAW_TRAIN_PATH,
    RAW_TEST_PATH,
    PROCESSED_PATH,
    DATASET_SUMMARY_FILE,
    REPORTS_DIR,
    TARGET,
    FEATURES,
)

# Cap for "time since previous transaction" (first transaction of a card
# has no previous one, so it gets this value)
MAX_GAP_SECONDS = 30 * 24 * 3600

# Raw columns that are personal identifiers or have no predictive use
DROP_COLUMNS = [
    "Unnamed: 0",
    "first",
    "last",
    "street",
    "city",
    "zip",
    "job",
    "trans_num",
    "unix_time",
    "merchant",
]


# --------------------------------------------------
# HELPER FUNCTIONS
# --------------------------------------------------

def haversine_km(lat1, lon1, lat2, lon2):
    """Great-circle distance between two points in kilometres."""
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = (
        np.sin(dlat / 2) ** 2
        + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    )
    return 6371.0 * 2 * np.arcsin(np.sqrt(a))


def is_night_hour(hour):
    """Late-night window (22:00 to 03:59)."""
    return ((hour >= 22) | (hour < 4)).astype(int)


# --------------------------------------------------
# CLEANING
# --------------------------------------------------

def load_raw_data():
    train_df = pd.read_csv(RAW_TRAIN_PATH)
    test_df = pd.read_csv(RAW_TEST_PATH)

    train_df["dataset"] = "train"
    test_df["dataset"] = "test"

    return pd.concat([train_df, test_df], ignore_index=True)


def clean_data(df):
    df = df.drop(columns=DROP_COLUMNS, errors="ignore").copy()

    df["trans_time"] = pd.to_datetime(df["trans_date_trans_time"])
    df["dob"] = pd.to_datetime(df["dob"])
    df = df.drop(columns=["trans_date_trans_time"])

    # Remove exact duplicate transactions
    df = df.drop_duplicates()

    # Rows without a timestamp, amount or label cannot be used
    df = df.dropna(subset=["trans_time", "amt", TARGET])

    df[TARGET] = df[TARGET].astype(int)

    return df


# --------------------------------------------------
# FEATURE ENGINEERING
# --------------------------------------------------

def add_card_history_features(df):
    """
    Behaviour features per card. Every feature uses only the current
    transaction and transactions BEFORE it, so nothing from the future
    leaks into a prediction.
    """
    df = df.sort_values(["cc_num", "trans_time"]).reset_index(drop=True)
    groups = df.groupby("cc_num", sort=False)

    # Number of earlier transactions on this card
    df["card_txn_number"] = groups.cumcount()

    # Seconds since the card's previous transaction
    previous_time = groups["trans_time"].shift(1)
    gap = (df["trans_time"] - previous_time).dt.total_seconds()
    gap = gap.fillna(MAX_GAP_SECONDS).clip(0, MAX_GAP_SECONDS)
    df["log_secs_since_last_txn"] = np.log1p(gap)

    # Current amount compared with the card's average of past amounts
    past_total = groups["amt"].cumsum() - df["amt"]
    past_mean = past_total / df["card_txn_number"].replace(0, np.nan)
    ratio = (df["amt"] / past_mean).fillna(1.0)
    df["amt_to_card_mean"] = ratio.clip(0, 50)

    # Count and total amount on the card in the last 24 hours
    # (includes the current transaction)
    rolling = (
        df.set_index("trans_time")
        .groupby("cc_num", sort=False)["amt"]
        .rolling("24h")
        .agg(["count", "sum"])
    )
    df["txn_count_24h"] = rolling["count"].to_numpy()
    df["log_amt_sum_24h"] = np.log1p(rolling["sum"].to_numpy())

    return df


def add_transaction_features(df):
    df["log_amt"] = np.log1p(df["amt"])
    df["hour"] = df["trans_time"].dt.hour
    df["day_of_week"] = df["trans_time"].dt.day_of_week
    df["is_night"] = is_night_hour(df["hour"])

    df["age"] = (
        (df["trans_time"] - df["dob"]).dt.days / 365.25
    ).round(1)

    df["distance_km"] = haversine_km(
        df["lat"], df["long"], df["merch_lat"], df["merch_long"]
    )

    df["log_city_pop"] = np.log1p(df["city_pop"])

    return df


def build_features(df):
    df = add_card_history_features(df)
    df = add_transaction_features(df)
    return df


def features_from_inputs(inputs):
    """
    Convert human-readable transaction details (used by the app and
    predict.py) into the model's feature columns.
    """
    hour = int(inputs["hour"])

    features = {
        "log_amt": np.log1p(float(inputs["amount"])),
        "hour": hour,
        "day_of_week": int(inputs["day_of_week"]),
        "is_night": int(hour >= 22 or hour < 4),
        "age": float(inputs["age"]),
        "distance_km": float(inputs["distance_km"]),
        "log_city_pop": np.log1p(float(inputs["city_pop"])),
        "log_secs_since_last_txn": np.log1p(
            min(float(inputs["minutes_since_last_txn"]) * 60, MAX_GAP_SECONDS)
        ),
        "txn_count_24h": int(inputs["txn_count_24h"]),
        "log_amt_sum_24h": np.log1p(float(inputs["amt_sum_24h"])),
        "amt_to_card_mean": min(
            float(inputs["amount"]) / max(float(inputs["card_avg_amount"]), 0.01),
            50.0,
        ),
        "card_txn_number": int(inputs["card_txn_number"]),
        "category": inputs["category"],
        "gender": inputs["gender"],
    }

    return pd.DataFrame([features])[FEATURES]


# --------------------------------------------------
# DATASET SUMMARY (used by the dashboard)
# --------------------------------------------------

def build_summary(df):
    fraud = df[df[TARGET] == 1]
    legit = df[df[TARGET] == 0]

    category_rate = (
        df.groupby("category")[TARGET].mean().sort_values(ascending=False)
    )
    hour_rate = df.groupby("hour")[TARGET].mean()

    return {
        "total_transactions": int(len(df)),
        "fraud_transactions": int(len(fraud)),
        "legit_transactions": int(len(legit)),
        "fraud_rate": float(df[TARGET].mean()),
        "total_fraud_amount": float(fraud["amt"].sum()),
        "avg_fraud_amount": float(fraud["amt"].mean()),
        "avg_legit_amount": float(legit["amt"].mean()),
        "unique_cards": int(df["cc_num"].nunique()),
        "start_date": str(df["trans_time"].min().date()),
        "end_date": str(df["trans_time"].max().date()),
        "train_rows": int((df["dataset"] == "train").sum()),
        "test_rows": int((df["dataset"] == "test").sum()),
        "fraud_rate_by_category": {
            key: float(value) for key, value in category_rate.items()
        },
        "fraud_rate_by_hour": {
            str(key): float(value) for key, value in hour_rate.items()
        },
    }


if __name__ == "__main__":

    print("Loading raw data...")
    df = load_raw_data()
    print("Before preprocessing:", df.shape)

    df = clean_data(df)

    print("Engineering features (this can take a minute)...")
    df = build_features(df)

    # Keep only what training and evaluation need
    keep_columns = FEATURES + [TARGET, "amt", "trans_time", "dataset"]
    processed = df[keep_columns].sort_values("trans_time")

    os.makedirs("data/processed", exist_ok=True)
    os.makedirs(REPORTS_DIR, exist_ok=True)

    processed.to_parquet(PROCESSED_PATH, index=False)

    summary = build_summary(df)
    with open(DATASET_SUMMARY_FILE, "w") as file:
        json.dump(summary, file, indent=4)

    print("After preprocessing:", processed.shape)

    print("\nMissing values in model features:")
    print(processed[FEATURES].isnull().sum().sum())

    print("\nFraud distribution:")
    print(processed[TARGET].value_counts())
    print(f"Fraud rate: {summary['fraud_rate']:.4%}")

    print("\nProcessed dataset saved to", PROCESSED_PATH)
    print("Dataset summary saved to", DATASET_SUMMARY_FILE)
