"""Unit tests for the training / scoring logic on small synthetic data."""
import numpy as np
import pandas as pd
import pytest

from src.pipeline import (MODEL_A_FEATURES, MODEL_B_FEATURES, VAL_START, assign_splits, best_f1_threshold,
                          evaluate, recall_threshold, tier_table, train_fraud_model)


def test_model_b_excludes_customer_identifying_features():
    assert "city_pop" not in MODEL_B_FEATURES and "age" not in MODEL_B_FEATURES
    assert set(MODEL_B_FEATURES) < set(MODEL_A_FEATURES)


def test_splits_are_chronological_and_test_file_is_untouched():
    t = pd.to_datetime(["2019-05-01 08:00", "2020-03-20 23:59", "2020-03-21 00:00", "2020-06-21 12:00",
                        "2020-07-01 09:30"])
    df = pd.DataFrame({"trans_date_trans_time": t, "source_file": ["train"] * 4 + ["test"]})
    assert assign_splits(df).tolist() == ["train", "train", "validation", "validation", "test"]
    assert (df["trans_date_trans_time"][assign_splits(df) == "validation"] >= VAL_START).all()


def test_best_f1_threshold_separates_perfectly_separable_scores():
    y = np.array([0, 0, 0, 1, 1])
    s = np.array([0.1, 0.2, 0.3, 0.8, 0.9])
    thr = best_f1_threshold(y, s)
    assert 0.3 < thr <= 0.8
    assert evaluate(y, s, thr)["F1"] == 1.0


def test_recall_threshold_reaches_target_recall():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 500)
    s = y * 0.5 + rng.random(500) * 0.6
    thr = recall_threshold(y, s, 0.95)
    assert ((s >= thr) & (y == 1)).sum() / y.sum() >= 0.95


def test_evaluate_confusion_counts_add_up():
    y = np.array([0, 1, 0, 1, 1, 0])
    s = np.array([0.9, 0.8, 0.1, 0.2, 0.7, 0.3])
    r = evaluate(y, s, 0.5)
    assert (r["TP"], r["FP"], r["FN"], r["TN"]) == (2, 1, 1, 2)
    assert r["Precision"] == pytest.approx(2 / 3) and r["Recall"] == pytest.approx(2 / 3)


def test_tier_table_totals():
    tiers = np.array(["High", "Low", "Low", "Medium", "High"])
    y = np.array([1, 0, 0, 1, 0])
    t = tier_table(tiers, y)
    assert t["transactions"].sum() == 5 and t["fraud_cases"].sum() == 2
    assert t.loc["High", "fraud_rate_in_tier_%"] == 50.0


@pytest.fixture(scope="module")
def toy_model():
    """Train the real pipeline on a small synthetic dataset where large night-time amounts are fraud."""
    rng = np.random.default_rng(1)
    n = 6000
    df = pd.DataFrame({
        "amt": rng.gamma(2, 40, n), "category": rng.choice(["grocery_pos", "shopping_net", "travel"], n),
        "hour": rng.integers(0, 24, n), "day_of_week": rng.integers(0, 7, n), "age": rng.uniform(18, 90, n),
        "city_pop": rng.integers(100, 100000, n), "distance_km": rng.uniform(0, 150, n),
        "amt_vs_card_avg": rng.lognormal(0, 0.5, n), "hours_since_prev": rng.exponential(8, n),
        "card_txn_24h": rng.integers(1, 10, n),
    })
    fraud_signal = (df["amt"] > 150) & ((df["hour"] >= 22) | (df["hour"] < 4))
    df["is_fraud"] = (fraud_signal & (rng.random(n) < 0.9)).astype(int)
    train, val, test = df.iloc[:4000], df.iloc[4000:5000], df.iloc[5000:]
    return train_fraud_model(train, val, MODEL_B_FEATURES, "toy"), test


def test_pipeline_learns_a_simple_pattern(toy_model):
    m, test = toy_model
    assert evaluate(test["is_fraud"].to_numpy(), m.raw_score(test), m.raw_threshold)["PR-AUC"] > 0.8


def test_calibrated_scores_are_probabilities_and_tiers_are_ordered(toy_model):
    m, test = toy_model
    cal = m.calibrated_score(test)
    assert ((cal >= 0) & (cal <= 1)).all()
    assert m.tier_medium <= m.tier_high
    tiers = m.tier(cal)
    order = {"Low": 0, "Medium": 1, "High": 2}
    ranks = np.array([order[t] for t in tiers])
    # a higher calibrated score never gets a lower tier
    sorted_ranks = ranks[np.argsort(cal)]
    assert (np.diff(sorted_ranks) >= 0).all()


def test_model_uses_only_its_own_features(toy_model):
    m, test = toy_model
    without_extra = test.drop(columns=["age", "city_pop"])
    np.testing.assert_allclose(m.raw_score(test), m.raw_score(without_extra))
