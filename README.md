# Fraud Intelligence Dashboard

### Machine Learning Detection of Fraudulent Credit Card Transactions

A machine learning application that scores credit card transactions for fraud risk. It compares four classification algorithms on a highly imbalanced dataset, engineers card-behaviour features, and provides an interactive Streamlit dashboard for transaction scoring, model comparison and alert-threshold analysis.

---

## Project Overview

Fraudulent transactions are rare, usually well under 1% of all payments, but each one costs money and customer trust. A useful fraud model must catch as much fraud as possible without blocking too many legitimate customers.

This project uses the Sparkov simulated credit card transactions dataset to:

- Engineer behavioural features such as spending velocity and deviation from a card's normal spend
- Train and compare four models with class-imbalance handling
- Evaluate on a **later, unseen time period** to reflect real deployment
- Tune the decision threshold and visualise the precision/recall trade-off

---

## Dashboard Screenshots

> Add screenshots to `screenshots/` after running the app.

### 1. Transaction Overview
![Overview](screenshots/1.PNG)

### 2. Model Performance
![Model Performance](screenshots/2.PNG)

### 3. Model Comparison
![Model Comparison](screenshots/3.PNG)

### 4. Fraud Patterns and Feature Importance
![Fraud Patterns](screenshots/4.PNG)

### 5. Transaction Scoring
![Transaction Scoring](screenshots/5.PNG)

### 6. Scoring Result
![Scoring Result](screenshots/6.PNG)

### 7. Threshold Explorer
![Threshold Explorer](screenshots/7.PNG)

### 8. About the Model
![About](screenshots/8.PNG)

---

## Key Features

- **Transaction Risk Scoring:** Estimate the fraud probability of a transaction and approve or flag it.
- **Behavioural Feature Engineering:** Card velocity, spend deviation, time-of-day and distance features.
- **Four ML Models:** Logistic Regression, Random Forest, Hist Gradient Boosting and XGBoost.
- **Imbalance-Aware Evaluation:** Precision, Recall, F1, PR-AUC and fraud value caught.
- **Threshold Explorer:** See how precision, recall and alert volume change with the decision threshold.
- **Feature Importance:** Permutation importance for the best model.
- **Prediction History:** Review and export scored transactions as CSV.

## Machine Learning Algorithms

| Algorithm | Imbalance handling |
|---|---|
| Logistic Regression | `class_weight="balanced"` |
| Random Forest | `class_weight="balanced_subsample"` |
| Hist Gradient Boosting | `class_weight="balanced"` |
| XGBoost | `scale_pos_weight` (legitimate / fraud ratio) |

The best model is selected using **validation PR-AUC**, and each model's decision threshold is tuned to maximise F1 on the validation period.

## Technology Stack

- Python
- Pandas and NumPy
- Scikit-learn
- XGBoost
- Matplotlib
- Streamlit
- Joblib
- Pytest

## Dataset

**Credit Card Transactions Fraud Detection Dataset (Sparkov simulation)**
Source: [Kaggle — kartik2112/fraud-detection](https://www.kaggle.com/datasets/kartik2112/fraud-detection)

- Simulated transactions generated with the Sparkov tool
- Two files: `fraudTrain.csv` (January 2019 – June 2020) and `fraudTest.csv` (June 2020 – December 2020)
- About 1.85 million transactions, of which roughly 0.5% are fraudulent
- Fields include timestamp, amount, merchant category, cardholder demographics and customer/merchant coordinates

The raw CSV files are not stored in this repository because of their size. Download them from Kaggle and place them in `data/raw/`.

## Feature Engineering

| Feature | Description |
|---|---|
| `log_amt` | Log-transformed transaction amount |
| `amt_to_card_mean` | Amount divided by the card's average **past** amount |
| `txn_count_24h` | Transactions on the card in the previous 24 hours |
| `log_amt_sum_24h` | Total spent on the card in the previous 24 hours |
| `log_secs_since_last_txn` | Time since the card's previous transaction |
| `card_txn_number` | Number of earlier transactions on the card |
| `hour`, `day_of_week`, `is_night` | Time-of-day and weekday patterns |
| `age` | Cardholder age at the time of transaction |
| `distance_km` | Haversine distance between customer and merchant |
| `log_city_pop` | Log of the customer's city population |
| `category`, `gender` | One-hot encoded categorical features |

All card-history features use only the current and **earlier** transactions, so no future information leaks into a prediction. Personal identifiers (names, street, card number, transaction ID) are removed.

## Evaluation Approach

- **Time-based split:** train on the earliest 80% of the training period, validate on the latest 20%, and test on the separate later period in `fraudTest.csv`.
- **Why not accuracy?** With about 0.5% fraud, a model that approves everything scores over 99% accuracy. PR-AUC, precision, recall and fraud value caught are the meaningful metrics.

## Model Performance

> Fill in from `reports/test_metrics.csv` after running `python -m src.evaluation`.

| Model | Precision | Recall | F1 Score | PR-AUC | Fraud Value Caught |
|---|---|---|---|---|---|
| Logistic Regression | | | | | |
| Random Forest | | | | | |
| Hist Gradient Boosting | | | | | |
| XGBoost | | | | | |

## Project Architecture

```text
Fraud-Detection/
│
├── app.py                      # Streamlit dashboard
├── README.md
├── requirements.txt
│
├── data/
│   ├── raw/                    # fraudTrain.csv, fraudTest.csv (from Kaggle)
│   └── processed/              # engineered features (generated)
│
├── models/                     # trained pipelines and thresholds
├── reports/                    # metrics, curves, importance, EDA figures
├── screenshots/
│
├── src/
│   ├── config.py               # paths, feature lists, settings
│   ├── preprocessing.py        # cleaning + feature engineering
│   ├── eda.py                  # exploratory analysis and figures
│   ├── split_data.py           # time-based train/validation/test split
│   ├── pipeline.py             # scikit-learn preprocessing pipeline
│   ├── train.py                # train, compare and tune thresholds
│   ├── evaluation.py           # test metrics, curves, importance
│   └── predict.py              # score a single transaction
│
└── tests/
    └── test_preprocessing.py   # feature engineering and leakage tests
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/tusharrkabadi1/Fraud-Detection.git
cd Fraud-Detection
```

### 2. Create and activate a virtual environment (Windows)

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Add the dataset

Download `fraudTrain.csv` and `fraudTest.csv` from Kaggle into `data/raw/`.

### 5. Run the pipeline

```bash
python -m src.preprocessing
python -m src.eda
python -m src.train
python -m src.evaluation
python -m pytest
```

### 6. Launch the dashboard

```bash
streamlit run app.py
```

## Dashboard Modules

1. **Overview:** Dataset KPIs, per-model test performance, model comparison, fraud patterns and feature importance.
2. **Score Transaction:** Enter transaction and card-history details to get a fraud probability and decision.
3. **Threshold Explorer:** Move the decision threshold and see precision, recall, false alarms and fraud value caught.
4. **Prediction History:** Review and export transactions scored in the session.
5. **About Model:** Algorithms, features, split strategy and metrics.

## Limitations

- The dataset is **simulated**, so fraud patterns are cleaner than in real payment data and scores will be higher than a real-world system would achieve.
- The dashboard asks for card-history values directly; a production system would compute them from a live transaction store.
- Warning signs shown in the scoring tab are simple rules for context, not model explanations.

## Future Improvements

- Add SHAP explanations for individual predictions.
- Cost-based threshold selection using fraud loss and review cost.
- Merchant-level and location-change features.
- Deploy to Streamlit Community Cloud.
- Stream scoring with a message queue and a feature store.

---

**Project:** Fraud Intelligence Dashboard
**Domain:** Machine Learning | Fraud Detection | Financial Risk Analytics
**Status:** Developed as an ML portfolio project
