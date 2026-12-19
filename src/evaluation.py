import os
import json

import joblib
import numpy as np
import pandas as pd

from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
)

from src.config import (
    MODELS_DIR,
    REPORTS_DIR,
    MODEL_FILES,
    THRESHOLDS_FILE,
    BEST_MODEL_NAME_FILE,
    TEST_METRICS_FILE,
    CONFUSION_FILE,
    THRESHOLD_CURVES_FILE,
    FEATURE_IMPORTANCE_FILE,
    RANDOM_STATE,
)
from src.split_data import load_splits


# --------------------------------------------------
# FOLDERS
# --------------------------------------------------

os.makedirs(REPORTS_DIR, exist_ok=True)


# --------------------------------------------------
# LOAD DATA (same time-based split used in training)
# --------------------------------------------------

splits = load_splits()

X_test = splits["test"]["X"]
y_test = splits["test"]["y"].to_numpy()
amount_test = splits["test"]["amt"].to_numpy()

X_val = splits["validation"]["X"]
y_val = splits["validation"]["y"]

total_fraud_amount = amount_test[y_test == 1].sum()

print("Test rows:", len(X_test), "| fraud:", int(y_test.sum()))


# --------------------------------------------------
# LOAD VALIDATION THRESHOLDS
# --------------------------------------------------

with open(THRESHOLDS_FILE, "r") as file:
    decision_thresholds = json.load(file)


# --------------------------------------------------
# HELPER: METRICS ACROSS A RANGE OF THRESHOLDS
# --------------------------------------------------

def threshold_curve(y_true, probabilities, amounts):
    """Precision / recall / alerts / fraud amount caught per threshold."""
    rows = []
    for threshold in np.round(np.arange(0.01, 1.00, 0.01), 2):
        flagged = probabilities >= threshold
        tp = int((flagged & (y_true == 1)).sum())
        fp = int((flagged & (y_true == 0)).sum())
        fn = int((~flagged & (y_true == 1)).sum())
        rows.append({
            "threshold": float(threshold),
            "precision": tp / (tp + fp) if (tp + fp) else 0.0,
            "recall": tp / (tp + fn) if (tp + fn) else 0.0,
            "alerts": tp + fp,
            "true_positives": tp,
            "false_positives": fp,
            "fraud_amount_caught": float(amounts[flagged & (y_true == 1)].sum()),
        })
    return rows


# --------------------------------------------------
# EVALUATE ALL MODELS
# --------------------------------------------------

results = []
confusion_matrices = {}
curves = {}

for name, filename in MODEL_FILES.items():

    print(f"\nEvaluating {name}...")

    model = joblib.load(f"{MODELS_DIR}/{filename}")

    threshold = decision_thresholds[name]

    probabilities = model.predict_proba(X_test)[:, 1]

    predictions = (probabilities >= threshold).astype(int)

    caught_amount = amount_test[(predictions == 1) & (y_test == 1)].sum()

    metrics = {
        "Model": name,
        "Threshold": threshold,
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(
            y_test, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_test, predictions, zero_division=0
        ),
        "F1 Score": f1_score(
            y_test, predictions, zero_division=0
        ),
        "ROC-AUC": roc_auc_score(y_test, probabilities),
        "PR-AUC": average_precision_score(y_test, probabilities),
        "Fraud Amount Caught": caught_amount / total_fraud_amount,
        "Alerts per 1,000 Txns": predictions.mean() * 1000,
    }

    results.append(metrics)

    cm = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1]
    )

    confusion_matrices[name] = cm.tolist()
    curves[name] = threshold_curve(y_test, probabilities, amount_test)

    print(f"Threshold: {threshold:.4f}")
    print(f"Precision: {metrics['Precision']:.4f}")
    print(f"Recall: {metrics['Recall']:.4f}")
    print(f"F1 Score: {metrics['F1 Score']:.4f}")
    print(f"ROC-AUC: {metrics['ROC-AUC']:.4f}")
    print(f"PR-AUC: {metrics['PR-AUC']:.4f}")
    print(f"Fraud amount caught: {metrics['Fraud Amount Caught']:.2%}")
    print("Confusion Matrix:")
    print(cm)


# --------------------------------------------------
# SAVE TEST RESULTS
# --------------------------------------------------

test_results = pd.DataFrame(results)
test_results.to_csv(TEST_METRICS_FILE, index=False)

with open(CONFUSION_FILE, "w") as file:
    json.dump(confusion_matrices, file, indent=4)

with open(THRESHOLD_CURVES_FILE, "w") as file:
    json.dump(
        {
            "total_fraud_cases": int(y_test.sum()),
            "total_transactions": int(len(y_test)),
            "total_fraud_amount": float(total_fraud_amount),
            "curves": curves,
        },
        file,
    )


# --------------------------------------------------
# FEATURE IMPORTANCE (best model, permutation on validation)
# --------------------------------------------------

with open(BEST_MODEL_NAME_FILE, "r") as file:
    best_model_name = file.read().strip()

print(f"\nCalculating permutation importance for {best_model_name}...")

best_model = joblib.load(f"{MODELS_DIR}/{MODEL_FILES[best_model_name]}")

# All validation fraud cases + a random sample of legitimate ones
# keeps this fast while still containing enough fraud examples
fraud_index = y_val[y_val == 1].index
legit_index = y_val[y_val == 0].sample(
    n=min(30000, int((y_val == 0).sum())),
    random_state=RANDOM_STATE
).index
sample_index = fraud_index.append(legit_index)

importance = permutation_importance(
    best_model,
    X_val.loc[sample_index],
    y_val.loc[sample_index],
    scoring="average_precision",
    n_repeats=3,
    random_state=RANDOM_STATE,
    n_jobs=1,
)

importance_df = pd.DataFrame({
    "Feature": X_val.columns,
    "Importance": importance.importances_mean,
    "Std": importance.importances_std,
}).sort_values("Importance", ascending=False)

importance_df.to_csv(FEATURE_IMPORTANCE_FILE, index=False)


# --------------------------------------------------
# DISPLAY FINAL RESULTS
# --------------------------------------------------

print("\n========== FINAL TEST RESULTS ==========")

print(
    test_results.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)

print("\n========== FEATURE IMPORTANCE (PR-AUC drop) ==========")
print(importance_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

print("\nAll model evaluations completed.")
