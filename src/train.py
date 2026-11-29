"""Train the final models and prepare the dashboard data.

Run from the project root:   python -m src.train

Outputs
  models/model_b.joblib           primary model (without city_pop and age)
  models/model_a.joblib           benchmark model (all ten features)
  reports/final_models.csv        validation and test metrics of both models, with their thresholds
  reports/final_risk_tiers.csv    risk-tier table of both models on the test split
  data/processed/dashboard_test.parquet   scored test transactions for the dashboard
  data/processed/card_history.parquet     transaction history per card for the dashboard
"""
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.features import build_features, load_sparkov
from src.pipeline import (MODEL_A_FEATURES, MODEL_B_FEATURES, assign_splits, brier, evaluate, tier_table,
                          train_fraud_model)

ROOT = Path(__file__).resolve().parents[1]


def main():
    start = time.time()
    print("Loading data and building features ...")
    df = build_features(load_sparkov(ROOT / "data" / "raw" / "sparkov"))
    df["split"] = assign_splits(df)
    parts = {s: df[df["split"] == s] for s in ["train", "validation", "test"]}
    y_test = parts["test"]["is_fraud"].to_numpy()

    (ROOT / "models").mkdir(exist_ok=True)
    (ROOT / "data" / "processed").mkdir(parents=True, exist_ok=True)

    rows, tiers, models = [], [], {}
    for key, name, features in [("b", "Model B (primary, without city_pop and age)", MODEL_B_FEATURES),
                                ("a", "Model A (benchmark, all features)", MODEL_A_FEATURES)]:
        print(f"Training {name} ...")
        m = train_fraud_model(parts["train"], parts["validation"], features, name)
        models[key] = m
        joblib.dump(m, ROOT / "models" / f"model_{key}.joblib")

        for s in ["validation", "test"]:
            raw = m.raw_score(parts[s])
            rows.append({"model": name, "split": s, **evaluate(parts[s]["is_fraud"].to_numpy(), raw, m.raw_threshold),
                         "raw_threshold_f1": m.raw_threshold, "tier_high_calibrated": m.tier_high,
                         "tier_medium_calibrated": m.tier_medium,
                         "brier_raw": brier(parts[s]["is_fraud"], raw),
                         "brier_calibrated": brier(parts[s]["is_fraud"], m.calibrator.predict(raw)),
                         "trees": m.info["trees"]})
        cal_test = m.calibrated_score(parts["test"])
        tiers.append(tier_table(m.tier(cal_test), y_test).assign(model=name))

    results = pd.DataFrame(rows)
    results.to_csv(ROOT / "reports" / "final_models.csv", index=False)
    pd.concat(tiers).to_csv(ROOT / "reports" / "final_risk_tiers.csv")
    print(results[["model", "split", "PR-AUC", "ROC-AUC", "Precision", "Recall", "F1"]].round(4).to_string(index=False))

    # ---- dashboard data (card numbers replaced by short aliases) ----
    cards = {c: f"Card {i + 1:04d}" for i, c in enumerate(sorted(df["cc_num"].unique()))}
    test = parts["test"].copy()
    b, a = models["b"], models["a"]
    test["raw_score"] = b.raw_score(test)
    test["risk_probability"] = b.calibrator.predict(test["raw_score"])
    test["risk_tier"] = b.tier(test["risk_probability"].to_numpy())
    test["benchmark_probability"] = a.calibrated_score(test)
    test["card"] = test["cc_num"].map(cards)
    keep = ["trans_num", "trans_date_trans_time", "card", "merchant", "category", "amt", "hour", "day_of_week",
            "age", "city_pop", "distance_km", "amt_vs_card_avg", "hours_since_prev", "card_txn_24h", "is_fraud",
            "raw_score", "risk_probability", "risk_tier", "benchmark_probability"]
    test[keep].to_parquet(ROOT / "data" / "processed" / "dashboard_test.parquet", index=False)

    history = df[["cc_num", "trans_date_trans_time", "amt", "category", "distance_km", "age", "city_pop"]].copy()
    history["card"] = history.pop("cc_num").map(cards)
    history.to_parquet(ROOT / "data" / "processed" / "card_history.parquet", index=False)

    summary = {k: {"name": m.name, "features": m.features, "raw_threshold_f1": m.raw_threshold,
                   "tier_high_calibrated": m.tier_high, "tier_medium_calibrated": m.tier_medium, **m.info}
               for k, m in models.items()}
    (ROOT / "reports" / "final_models.json").write_text(json.dumps(summary, indent=2))
    print(f"Done in {time.time() - start:.0f} s")


if __name__ == "__main__":
    main()
