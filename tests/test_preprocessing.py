import numpy as np
import pandas as pd

from src.config import FEATURES
from src.preprocessing import (
    add_card_history_features,
    features_from_inputs,
    haversine_km,
    is_night_hour,
)


def make_transactions():
    """Two cards with interleaved transactions, deliberately unsorted."""
    return pd.DataFrame({
        "cc_num": [1, 2, 1, 1, 2, 1],
        "trans_time": pd.to_datetime([
            "2020-01-02 10:00",
            "2020-01-01 09:00",
            "2020-01-01 08:00",
            "2020-01-01 20:00",
            "2020-01-01 12:00",
            "2020-01-05 10:00",
        ]),
        "amt": [30.0, 100.0, 10.0, 20.0, 50.0, 400.0],
    })


def test_haversine_known_distance():
    # London -> Paris is roughly 344 km
    distance = haversine_km(51.5074, -0.1278, 48.8566, 2.3522)
    assert 330 < distance < 360


def test_is_night_hour():
    hours = pd.Series([0, 3, 4, 12, 21, 22, 23])
    assert is_night_hour(hours).tolist() == [1, 1, 0, 0, 0, 1, 1]


def test_card_history_uses_only_past_transactions():
    df = add_card_history_features(make_transactions())
    card_1 = df[df["cc_num"] == 1].reset_index(drop=True)

    # Sorted in time order per card
    assert card_1["amt"].tolist() == [10.0, 20.0, 30.0, 400.0]

    # Number of earlier transactions
    assert card_1["card_txn_number"].tolist() == [0, 1, 2, 3]

    # First transaction has no history -> ratio 1.0
    # Last: 400 / mean(10, 20, 30) = 20
    assert card_1.loc[0, "amt_to_card_mean"] == 1.0
    assert np.isclose(card_1.loc[3, "amt_to_card_mean"], 20.0)


def test_rolling_24h_window_matches_brute_force():
    raw = make_transactions()
    df = add_card_history_features(raw)

    for _, row in df.iterrows():
        window = raw[
            (raw["cc_num"] == row["cc_num"])
            & (raw["trans_time"] > row["trans_time"] - pd.Timedelta("24h"))
            & (raw["trans_time"] <= row["trans_time"])
        ]
        assert row["txn_count_24h"] == len(window)
        assert np.isclose(row["log_amt_sum_24h"], np.log1p(window["amt"].sum()))


def test_features_from_inputs_has_model_columns():
    features = features_from_inputs({
        "amount": 120.0,
        "category": "grocery_pos",
        "hour": 23,
        "day_of_week": 2,
        "gender": "M",
        "age": 40,
        "distance_km": 50,
        "city_pop": 10000,
        "minutes_since_last_txn": 90,
        "txn_count_24h": 3,
        "amt_sum_24h": 200,
        "card_avg_amount": 60,
        "card_txn_number": 100,
    })

    assert list(features.columns) == FEATURES
    assert features.loc[0, "is_night"] == 1
    assert np.isclose(features.loc[0, "amt_to_card_mean"], 2.0)
