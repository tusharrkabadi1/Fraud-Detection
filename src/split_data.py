import pandas as pd

from src.config import (
    PROCESSED_PATH,
    TARGET,
    FEATURES,
    VALIDATION_FRACTION,
)


def load_splits():
    """
    Time-based split (no shuffling):

    - Train:      earliest 80% of fraudTrain.csv
    - Validation: latest 20% of fraudTrain.csv
    - Test:       fraudTest.csv (a later, unseen time period)

    Fraud patterns change over time, so a random split would let the
    model learn from the "future" and overstate performance.
    """
    df = pd.read_parquet(PROCESSED_PATH)

    development = df[df["dataset"] == "train"].sort_values("trans_time")
    test = df[df["dataset"] == "test"].sort_values("trans_time")

    cutoff_index = int(len(development) * (1 - VALIDATION_FRACTION))
    train = development.iloc[:cutoff_index]
    validation = development.iloc[cutoff_index:]

    splits = {}
    for name, part in [
        ("train", train),
        ("validation", validation),
        ("test", test),
    ]:
        splits[name] = {
            "X": part[FEATURES],
            "y": part[TARGET],
            "amt": part["amt"],
            "start": part["trans_time"].min(),
            "end": part["trans_time"].max(),
        }

    return splits


if __name__ == "__main__":

    splits = load_splits()

    for name, part in splits.items():
        print(f"\n{name.upper()} SET: {part['X'].shape}")
        print(f"Period: {part['start']}  ->  {part['end']}")
        print(f"Fraud cases: {int(part['y'].sum()):,} "
              f"({part['y'].mean():.4%})")

    print("\nData splitting completed!")
