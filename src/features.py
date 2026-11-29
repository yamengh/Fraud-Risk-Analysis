"""Loading and feature engineering for the Sparkov credit card dataset.

Every feature uses only the current transaction and the same card's *earlier*
transactions, so it could be computed at the moment a transaction is assessed.
"""
from pathlib import Path

import numpy as np
import pandas as pd

# Columns not given to the model, and why
DROPPED_COLUMNS = {
    "first, last, street": "personal data",
    "trans_num": "transaction identifier",
    "cc_num": "card identifier (only used to group a card's own history)",
    "merchant": "693 simulated merchant names; high cardinality, no meaning beyond the name",
    "job": "about 500 job titles; high cardinality",
    "city, state, zip": "location identifiers",
    "lat, long, merch_lat, merch_long": "raw coordinates; summarised as distance_km",
    "gender": "sensitive attribute; excluded so risk scores do not depend on it",
    "dob": "replaced by age",
    "trans_date_trans_time, unix_time": "replaced by hour, day_of_week and card-history features",
}

# Features given to the model, with a human-readable meaning (used in explanations)
FEATURES = {
    "amt": "Transaction amount (USD)",
    "category": "Merchant category (14 values)",
    "hour": "Hour of day (0-23)",
    "day_of_week": "Day of week (0 = Monday)",
    "age": "Card holder's age at the time of the transaction (years)",
    "city_pop": "Population of the card holder's city",
    "distance_km": "Distance between card holder and merchant (km)",
    "amt_vs_card_avg": "Amount divided by the average of this card's previous transactions",
    "hours_since_prev": "Hours since this card's previous transaction",
    "card_txn_24h": "Number of transactions on this card in the last 24 hours (including this one)",
}

# Value used for a card's very first transaction, when there is no previous one (one week)
FIRST_TXN_GAP_HOURS = 168.0


def load_sparkov(raw_dir: Path) -> pd.DataFrame:
    """Load the provided train and test files and mark which file each row came from."""
    train = pd.read_csv(Path(raw_dir) / "fraudTrain.csv", index_col=0)
    test = pd.read_csv(Path(raw_dir) / "fraudTest.csv", index_col=0)
    train["source_file"], test["source_file"] = "train", "test"
    df = pd.concat([train, test], ignore_index=True)
    df["trans_date_trans_time"] = pd.to_datetime(df["trans_date_trans_time"])
    df["dob"] = pd.to_datetime(df["dob"])
    return df


def _haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371 * 2 * np.arcsin(np.sqrt(a))


def _count_last_24h(seconds: pd.Series) -> np.ndarray:
    """For each transaction, count the card's transactions in the preceding 24 hours (inclusive)."""
    t = seconds.to_numpy()
    return np.arange(len(t)) - np.searchsorted(t, t - 86_400, side="left") + 1


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add the model features. Returns a copy sorted by transaction time."""
    df = df.sort_values(["cc_num", "trans_date_trans_time"], kind="stable").copy()
    t = df["trans_date_trans_time"]
    seconds = (t - pd.Timestamp("1970-01-01")).dt.total_seconds()

    df["hour"] = t.dt.hour
    df["day_of_week"] = t.dt.day_of_week
    df["age"] = (t - df["dob"]).dt.days / 365.25
    df["distance_km"] = _haversine_km(df["lat"], df["long"], df["merch_lat"], df["merch_long"])

    # Card history: only earlier transactions of the same card are used
    g = df.groupby("cc_num", sort=False)
    n_prev = g.cumcount()
    prev_mean = (g["amt"].cumsum() - df["amt"]) / n_prev.replace(0, np.nan)
    df["amt_vs_card_avg"] = (df["amt"] / prev_mean).fillna(1.0)
    df["hours_since_prev"] = (seconds.groupby(df["cc_num"]).diff() / 3600).fillna(FIRST_TXN_GAP_HOURS)
    df["card_txn_24h"] = seconds.groupby(df["cc_num"]).transform(_count_last_24h)

    return df.sort_values("trans_date_trans_time", kind="stable").reset_index(drop=True)


def features_for_new_transaction(history: pd.DataFrame, when: pd.Timestamp, amt: float, category: str,
                                 distance_km: float, age: float = np.nan, city_pop: float = np.nan) -> pd.DataFrame:
    """Build the model features for one new transaction of a card.

    `history` holds the card's earlier transactions with columns `trans_date_trans_time` and `amt`.
    Only transactions strictly before `when` are used, exactly as in `build_features`.
    """
    past = history[history["trans_date_trans_time"] < when].sort_values("trans_date_trans_time")
    if len(past):
        amt_vs_card_avg = amt / past["amt"].mean()
        hours_since_prev = (when - past["trans_date_trans_time"].iloc[-1]).total_seconds() / 3600
    else:
        amt_vs_card_avg, hours_since_prev = 1.0, FIRST_TXN_GAP_HOURS
    card_txn_24h = int((past["trans_date_trans_time"] >= when - pd.Timedelta(hours=24)).sum()) + 1
    return pd.DataFrame([{
        "amt": amt, "category": category, "hour": when.hour, "day_of_week": when.day_of_week, "age": age,
        "city_pop": city_pop, "distance_km": distance_km, "amt_vs_card_avg": amt_vs_card_avg,
        "hours_since_prev": hours_since_prev, "card_txn_24h": card_txn_24h,
    }])
