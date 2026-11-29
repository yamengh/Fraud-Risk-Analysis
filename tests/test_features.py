"""Unit tests for feature engineering: correctness and absence of future information."""
import numpy as np
import pandas as pd
import pytest

from src.features import FIRST_TXN_GAP_HOURS, build_features, features_for_new_transaction


def make_transactions():
    """Two cards; card 1 has four transactions, card 2 has one."""
    rows = [
        (1, "2020-01-01 10:00:00", 10.0), (1, "2020-01-01 12:00:00", 30.0),
        (1, "2020-01-02 11:00:00", 100.0), (1, "2020-01-05 09:00:00", 20.0),
        (2, "2020-01-01 11:00:00", 50.0),
    ]
    df = pd.DataFrame(rows, columns=["cc_num", "trans_date_trans_time", "amt"])
    df["trans_date_trans_time"] = pd.to_datetime(df["trans_date_trans_time"])
    df["dob"] = pd.Timestamp("1980-06-15")
    df["lat"], df["long"], df["merch_lat"], df["merch_long"] = 47.0, 19.0, 47.0, 19.0
    return df


def card(df, cc):
    return df[df["cc_num"] == cc].sort_values("trans_date_trans_time").reset_index(drop=True)


def test_first_transaction_of_a_card_has_neutral_history_features():
    f = build_features(make_transactions())
    first = card(f, 1).iloc[0]
    assert first["amt_vs_card_avg"] == 1.0
    assert first["hours_since_prev"] == FIRST_TXN_GAP_HOURS
    assert first["card_txn_24h"] == 1


def test_amount_is_compared_with_the_average_of_previous_transactions_only():
    c = card(build_features(make_transactions()), 1)
    assert c.loc[1, "amt_vs_card_avg"] == pytest.approx(30 / 10)
    assert c.loc[2, "amt_vs_card_avg"] == pytest.approx(100 / np.mean([10, 30]))
    assert c.loc[3, "amt_vs_card_avg"] == pytest.approx(20 / np.mean([10, 30, 100]))


def test_time_gap_and_24h_count():
    c = card(build_features(make_transactions()), 1)
    assert c["hours_since_prev"].tolist()[1:] == pytest.approx([2.0, 23.0, 70.0])
    # 2020-01-02 11:00 -> the 12:00 transaction of the previous day is within 24 h, 10:00 is not
    assert c["card_txn_24h"].tolist() == [1, 2, 2, 1]


def test_cards_do_not_share_history():
    c2 = card(build_features(make_transactions()), 2).iloc[0]
    assert c2["amt_vs_card_avg"] == 1.0 and c2["card_txn_24h"] == 1


def test_changing_a_future_transaction_does_not_change_earlier_features():
    original = build_features(make_transactions())
    changed_input = make_transactions()
    changed_input.loc[3, "amt"] = 99999.0          # last transaction of card 1
    changed = build_features(changed_input)
    cols = ["amt_vs_card_avg", "hours_since_prev", "card_txn_24h"]
    before = card(original, 1).loc[:2, cols]
    after = card(changed, 1).loc[:2, cols]
    pd.testing.assert_frame_equal(before, after)


def test_time_and_age_features():
    c = card(build_features(make_transactions()), 1).iloc[0]
    assert c["hour"] == 10 and c["day_of_week"] == 2   # 1 Jan 2020 was a Wednesday
    assert 39 < c["age"] < 40
    assert c["distance_km"] == pytest.approx(0.0)


def test_new_transaction_features_match_batch_features():
    """The dashboard's single-transaction path must give the same features as training."""
    df = make_transactions()
    batch = card(build_features(df), 1).iloc[3]
    hist = df[df["cc_num"] == 1].iloc[:3][["trans_date_trans_time", "amt"]]
    single = features_for_new_transaction(hist, pd.Timestamp("2020-01-05 09:00:00"), 20.0, "misc_net", 0.0).iloc[0]
    for col in ["amt_vs_card_avg", "hours_since_prev", "card_txn_24h", "hour", "day_of_week"]:
        assert single[col] == pytest.approx(batch[col]), col


def test_new_transaction_ignores_history_after_its_time():
    df = make_transactions()
    hist = df[df["cc_num"] == 1][["trans_date_trans_time", "amt"]]
    f = features_for_new_transaction(hist, pd.Timestamp("2020-01-01 13:00:00"), 40.0, "misc_net", 0.0).iloc[0]
    assert f["amt_vs_card_avg"] == pytest.approx(40 / np.mean([10, 30]))
    assert f["card_txn_24h"] == 3
