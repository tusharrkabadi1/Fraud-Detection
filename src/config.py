"""Shared paths and feature definitions for the fraud detection project."""

# --------------------------------------------------
# DATA PATHS
# --------------------------------------------------

RAW_TRAIN_PATH = "data/raw/fraudTrain.csv"
RAW_TEST_PATH = "data/raw/fraudTest.csv"
PROCESSED_PATH = "data/processed/transactions_features.parquet"

# --------------------------------------------------
# OUTPUT FOLDERS AND FILES
# --------------------------------------------------

MODELS_DIR = "models"
REPORTS_DIR = "reports"
FIGURES_DIR = "reports/figures"

THRESHOLDS_FILE = "models/decision_thresholds.json"
BEST_MODEL_FILE = "models/best_model.pkl"
BEST_MODEL_NAME_FILE = "models/best_model_name.txt"

DATASET_SUMMARY_FILE = "reports/dataset_summary.json"
COMPARISON_FILE = "reports/model_comparison.csv"
TEST_METRICS_FILE = "reports/test_metrics.csv"
CONFUSION_FILE = "reports/confusion_matrices.json"
THRESHOLD_CURVES_FILE = "reports/threshold_curves.json"
FEATURE_IMPORTANCE_FILE = "reports/feature_importance.csv"

MODEL_FILES = {
    "Logistic Regression": "logistic_regression.pkl",
    "Random Forest": "random_forest.pkl",
    "Hist Gradient Boosting": "hist_gradient_boosting.pkl",
    "XGBoost": "xgboost.pkl",
}

# --------------------------------------------------
# TARGET AND FEATURES
# --------------------------------------------------

TARGET = "is_fraud"

NUMERICAL_FEATURES = [
    "log_amt",
    "hour",
    "day_of_week",
    "is_night",
    "age",
    "distance_km",
    "log_city_pop",
    "log_secs_since_last_txn",
    "txn_count_24h",
    "log_amt_sum_24h",
    "amt_to_card_mean",
    "card_txn_number",
]

CATEGORICAL_FEATURES = [
    "category",
    "gender",
]

FEATURES = NUMERICAL_FEATURES + CATEGORICAL_FEATURES

# Transaction categories present in the Sparkov dataset
CATEGORIES = [
    "entertainment",
    "food_dining",
    "gas_transport",
    "grocery_net",
    "grocery_pos",
    "health_fitness",
    "home",
    "kids_pets",
    "misc_net",
    "misc_pos",
    "personal_care",
    "shopping_net",
    "shopping_pos",
    "travel",
]

# Last 20% of the training period (by time) is used for validation
VALIDATION_FRACTION = 0.20

RANDOM_STATE = 42
