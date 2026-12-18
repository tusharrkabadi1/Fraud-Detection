import os
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.config import (
    PROCESSED_PATH,
    DATASET_SUMMARY_FILE,
    FIGURES_DIR,
    TARGET,
)

# Run after: python -m src.preprocessing

os.makedirs(FIGURES_DIR, exist_ok=True)

df = pd.read_parquet(PROCESSED_PATH)

with open(DATASET_SUMMARY_FILE, "r") as file:
    summary = json.load(file)


# --------------------------------------------------
# TEXT OVERVIEW
# --------------------------------------------------

print("\n========== DATASET OVERVIEW ==========")
print("Shape:", df.shape)
print("Period:", summary["start_date"], "->", summary["end_date"])
print("Unique cards:", summary["unique_cards"])

print("\n========== FIRST 5 ROWS ==========")
print(df.head())

print("\n========== MISSING VALUES ==========")
print(df.isnull().sum())

print("\n========== FRAUD DISTRIBUTION ==========")
print(df[TARGET].value_counts())
print(df[TARGET].value_counts(normalize=True) * 100)

print("\n========== AMOUNT: FRAUD VS LEGITIMATE ==========")
print(df.groupby(TARGET)["amt"].describe())

print("\n========== FRAUD RATE BY CATEGORY ==========")
print(
    df.groupby("category")[TARGET]
    .mean()
    .sort_values(ascending=False)
    .map(lambda x: f"{x:.3%}")
)

print("\n========== FEATURE MEANS: FRAUD VS LEGITIMATE ==========")
numeric = df.select_dtypes("number").drop(columns=[TARGET])
print(numeric.groupby(df[TARGET]).mean().T.round(3))


# --------------------------------------------------
# FIGURES
# --------------------------------------------------

plt.style.use("seaborn-v0_8-darkgrid")

# Amount distribution
fig, ax = plt.subplots(figsize=(8, 4.5))
for label, color, name in [(0, "#35C6B0", "Legitimate"), (1, "#E5534B", "Fraud")]:
    ax.hist(
        df.loc[df[TARGET] == label, "log_amt"],
        bins=60, alpha=0.6, density=True, color=color, label=name,
    )
ax.set_title("Transaction amount (log scale): fraud vs legitimate")
ax.set_xlabel("log(1 + amount)")
ax.legend()
fig.tight_layout()
fig.savefig(f"{FIGURES_DIR}/amount_distribution.png", dpi=120)
plt.close(fig)

# Fraud rate by hour
hour_rate = df.groupby("hour")[TARGET].mean() * 100
fig, ax = plt.subplots(figsize=(8, 4.5))
ax.bar(hour_rate.index, hour_rate.values, color="#E5534B")
ax.set_title("Fraud rate by hour of day")
ax.set_xlabel("Hour")
ax.set_ylabel("Fraud rate (%)")
fig.tight_layout()
fig.savefig(f"{FIGURES_DIR}/fraud_rate_by_hour.png", dpi=120)
plt.close(fig)

# Fraud rate by category
category_rate = (
    df.groupby("category")[TARGET].mean().sort_values() * 100
)
fig, ax = plt.subplots(figsize=(8, 5.5))
ax.barh(category_rate.index, category_rate.values, color="#35C6B0")
ax.set_title("Fraud rate by merchant category")
ax.set_xlabel("Fraud rate (%)")
fig.tight_layout()
fig.savefig(f"{FIGURES_DIR}/fraud_rate_by_category.png", dpi=120)
plt.close(fig)

print(f"\nEDA figures saved to {FIGURES_DIR}/")
