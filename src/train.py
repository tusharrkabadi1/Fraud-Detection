import os
import json
import time

import joblib
import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import (
    RandomForestClassifier,
    HistGradientBoostingClassifier,
)

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    precision_recall_curve,
)

from xgboost import XGBClassifier

from src.config import (
    MODELS_DIR,
    REPORTS_DIR,
    MODEL_FILES,
    THRESHOLDS_FILE,
    BEST_MODEL_FILE,
    BEST_MODEL_NAME_FILE,
    COMPARISON_FILE,
    RANDOM_STATE,
)
from src.pipeline import preprocessor
from src.split_data import load_splits


# --------------------------------------------------
# CREATE REQUIRED FOLDERS
# --------------------------------------------------

os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(REPORTS_DIR, exist_ok=True)


# --------------------------------------------------
# LOAD TIME-BASED SPLITS
# --------------------------------------------------

splits = load_splits()

X_train, y_train = splits["train"]["X"], splits["train"]["y"]
X_val, y_val = splits["validation"]["X"], splits["validation"]["y"]

print("Training rows:", len(X_train), "| fraud:", int(y_train.sum()))
print("Validation rows:", len(X_val), "| fraud:", int(y_val.sum()))

# Ratio used by XGBoost to up-weight the rare fraud class
scale_pos_weight = float((y_train == 0).sum() / max((y_train == 1).sum(), 1))


# --------------------------------------------------
# DEFINE MODELS
# --------------------------------------------------

models = {
    "Logistic Regression": LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        random_state=RANDOM_STATE
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=150,
        max_depth=14,
        min_samples_leaf=5,
        max_samples=0.3,
        class_weight="balanced_subsample",
        random_state=RANDOM_STATE,
        n_jobs=-1
    ),

    "Hist Gradient Boosting": HistGradientBoostingClassifier(
        max_iter=300,
        learning_rate=0.08,
        max_leaf_nodes=31,
        l2_regularization=1.0,
        class_weight="balanced",
        random_state=RANDOM_STATE
    ),

    "XGBoost": XGBClassifier(
        n_estimators=400,
        max_depth=6,
        learning_rate=0.08,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight,
        eval_metric="aucpr",
        tree_method="hist",
        random_state=RANDOM_STATE,
        n_jobs=-1
    )
}


# --------------------------------------------------
# TRAIN ALL MODELS
# --------------------------------------------------

results = []
decision_thresholds = {}

for name, classifier in models.items():

    print(f"\nTraining {name}...")
    start_time = time.time()

    pipeline = Pipeline([
        ("preprocessor", clone(preprocessor)),
        ("classifier", classifier)
    ])

    pipeline.fit(X_train, y_train)

    training_seconds = time.time() - start_time

    # Save individual trained model (compressed to stay well under
    # GitHub's 100 MB file limit)
    joblib.dump(pipeline, f"{MODELS_DIR}/{MODEL_FILES[name]}", compress=3)

    # Validation probabilities
    probabilities = pipeline.predict_proba(X_val)[:, 1]

    # Validation threshold optimization (maximise F1)
    precision_values, recall_values, thresholds = (
        precision_recall_curve(y_val, probabilities)
    )

    f1_values = (
        2 * precision_values[:-1] * recall_values[:-1]
        / (
            precision_values[:-1]
            + recall_values[:-1]
            + 1e-10
        )
    )

    best_index = int(np.argmax(f1_values))
    best_threshold = float(thresholds[best_index])

    decision_thresholds[name] = best_threshold

    # Validation predictions at the selected threshold (same rule as
    # evaluation.py uses on the test set, so the two tables compare)
    predictions = (probabilities >= best_threshold).astype(int)

    result = {
        "Model": name,
        "Threshold": best_threshold,
        "Accuracy": accuracy_score(y_val, predictions),
        "Precision": precision_score(
            y_val, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_val, predictions, zero_division=0
        ),
        "F1 Score": f1_score(
            y_val, predictions, zero_division=0
        ),
        "ROC-AUC": roc_auc_score(y_val, probabilities),
        "PR-AUC": average_precision_score(y_val, probabilities),
        "Training Time (s)": round(training_seconds, 1)
    }

    results.append(result)

    print(f"Training time: {training_seconds:.1f}s")
    print(f"Validation PR-AUC: {result['PR-AUC']:.4f}")
    print(f"Selected threshold: {best_threshold:.4f}")


# --------------------------------------------------
# SAVE VALIDATION RESULTS
# --------------------------------------------------

comparison = pd.DataFrame(results)

comparison = comparison.sort_values(
    by="PR-AUC",
    ascending=False
)

comparison.to_csv(COMPARISON_FILE, index=False)


# --------------------------------------------------
# SAVE DECISION THRESHOLDS
# --------------------------------------------------

with open(THRESHOLDS_FILE, "w") as file:
    json.dump(decision_thresholds, file, indent=4)


# --------------------------------------------------
# SAVE BEST MODEL
# --------------------------------------------------

best_model_name = comparison.iloc[0]["Model"]
best_model = joblib.load(
    f"{MODELS_DIR}/{MODEL_FILES[best_model_name]}"
)

joblib.dump(best_model, BEST_MODEL_FILE, compress=3)

with open(BEST_MODEL_NAME_FILE, "w") as file:
    file.write(best_model_name)


# --------------------------------------------------
# DISPLAY RESULTS
# --------------------------------------------------

print("\n========== VALIDATION MODEL COMPARISON ==========")

print(
    comparison.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)

print("\nBEST MODEL:", best_model_name)
print("All four models saved successfully.")
