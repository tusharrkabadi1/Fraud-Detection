import json

import joblib

from src.config import BEST_MODEL_FILE, BEST_MODEL_NAME_FILE, THRESHOLDS_FILE
from src.preprocessing import features_from_inputs

# Load trained model and its validation-selected threshold
model = joblib.load(BEST_MODEL_FILE)

with open(BEST_MODEL_NAME_FILE, "r") as file:
    best_model_name = file.read().strip()

with open(THRESHOLDS_FILE, "r") as file:
    threshold = float(json.load(file)[best_model_name])


def predict_fraud(transaction):
    # Convert transaction details into model features
    features = features_from_inputs(transaction)

    # Predict fraud probability
    probability = float(model.predict_proba(features)[0][1])

    # Apply selected threshold
    prediction = int(probability >= threshold)

    return {
        "Fraud Probability": round(probability * 100, 2),
        "Prediction": "Flag as Fraud" if prediction == 1 else "Approve",
    }


if __name__ == "__main__":

    # Example: large late-night online purchase, far above the card's
    # usual spend, after a burst of activity
    transaction = {
        "amount": 950.00,
        "category": "shopping_net",
        "hour": 23,
        "day_of_week": 5,
        "gender": "F",
        "age": 52,
        "distance_km": 80,
        "city_pop": 25000,
        "minutes_since_last_txn": 15,
        "txn_count_24h": 6,
        "amt_sum_24h": 2400,
        "card_avg_amount": 60,
        "card_txn_number": 400,
    }

    result = predict_fraud(transaction)

    print("\n========== TRANSACTION FRAUD PREDICTION ==========")
    print("Model:", best_model_name)
    print("Fraud Probability:", result["Fraud Probability"], "%")
    print("Prediction:", result["Prediction"])
