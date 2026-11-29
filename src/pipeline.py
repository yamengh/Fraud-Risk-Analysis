"""Shared training, scoring and evaluation logic for the final fraud models.

Used by the training script (src/train.py), the experiment notebooks and the dashboard,
so that every part of the project scores transactions in exactly the same way.
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, early_stopping
from sklearn.compose import ColumnTransformer
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score, brier_score_loss)
from sklearn.preprocessing import OneHotEncoder

from src.features import FEATURES

SEED = 42
VAL_START = pd.Timestamp("2020-03-21")  # last three months of the provided training file

# Model A: all ten features (performance benchmark)
MODEL_A_FEATURES = list(FEATURES)
# Model B: without the customer-identifying features (primary model, as agreed with the supervisor)
MODEL_B_FEATURES = [f for f in FEATURES if f not in ("city_pop", "age")]

LGBM_PARAMS = dict(n_estimators=3000, learning_rate=0.05, num_leaves=63, subsample=0.8, subsample_freq=1,
                   colsample_bytree=0.8, random_state=SEED, verbose=-1)
TIERS = ["Low", "Medium", "High"]


def assign_splits(df: pd.DataFrame) -> pd.Series:
    """train / validation / test. The provided test file stays untouched; validation = last 3 months of the train file."""
    t = df["trans_date_trans_time"]
    split = np.where(df["source_file"] == "test", "test", np.where(t >= VAL_START, "validation", "train"))
    return pd.Series(split, index=df.index, name="split")


def make_preprocessor() -> ColumnTransformer:
    """One-hot encode the merchant category; all other features are numeric and used as they are."""
    return ColumnTransformer(
        [("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["category"])],
        remainder="passthrough", verbose_feature_names_out=False).set_output(transform="pandas")


def best_f1_threshold(y_true, scores) -> float:
    """Threshold that maximises F1 on the given (validation) data."""
    prec, rec, thr = precision_recall_curve(y_true, scores)
    f1 = 2 * prec * rec / np.clip(prec + rec, 1e-12, None)
    return float(thr[np.argmax(f1[:-1])])


def recall_threshold(y_true, scores, target_recall: float) -> float:
    """Highest threshold that still reaches the target recall on the given (validation) data."""
    _, rec, thr = precision_recall_curve(y_true, scores)
    return float(thr[rec[:-1] >= target_recall].max())


def evaluate(y_true, scores, threshold: float) -> dict:
    pred = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {"PR-AUC": average_precision_score(y_true, scores), "ROC-AUC": roc_auc_score(y_true, scores),
            "Precision": precision_score(y_true, pred, zero_division=0), "Recall": recall_score(y_true, pred),
            "F1": f1_score(y_true, pred), "TP": int(tp), "FP": int(fp), "FN": int(fn), "TN": int(tn)}


@dataclass
class FraudModel:
    """A trained, calibrated fraud model with its decision thresholds.

    Two kinds of score are kept apart on purpose:
    * raw score        – LightGBM output. Because of class weighting it is NOT a probability.
                         `raw_threshold` (F1-optimal on validation) is expressed on this scale.
    * calibrated score – isotonic-calibrated estimate of the fraud probability.
                         The risk-tier thresholds are expressed on this scale.
    """
    name: str
    features: list
    preprocessor: ColumnTransformer
    model: LGBMClassifier
    calibrator: IsotonicRegression
    raw_threshold: float
    tier_high: float      # calibrated probability, F1-optimal on validation
    tier_medium: float    # calibrated probability that still captures 95 % of validation fraud
    info: dict = field(default_factory=dict)

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        return self.preprocessor.transform(df[self.features])

    def raw_score(self, df: pd.DataFrame) -> np.ndarray:
        return self.model.predict_proba(self.transform(df))[:, 1]

    def calibrated_score(self, df: pd.DataFrame) -> np.ndarray:
        return self.calibrator.predict(self.raw_score(df))

    def tier(self, calibrated: np.ndarray) -> np.ndarray:
        return np.select([calibrated >= self.tier_high, calibrated >= self.tier_medium], ["High", "Medium"], "Low")


def fit_lgbm(X_train, y_train, X_val, y_val) -> LGBMClassifier:
    """Class-weighted LightGBM with early stopping on validation PR-AUC (average precision)."""
    neg, pos = np.bincount(y_train)
    model = LGBMClassifier(**LGBM_PARAMS, scale_pos_weight=neg / pos)
    model.fit(X_train, y_train, eval_X=(X_val,), eval_y=(y_val,), eval_metric="average_precision",
              callbacks=[early_stopping(100, verbose=False)])
    return model


def train_fraud_model(train: pd.DataFrame, val: pd.DataFrame, features: list, name: str) -> FraudModel:
    """Fit preprocessing and model on `train`; choose thresholds and calibration on `val` only."""
    pre = make_preprocessor().fit(train[features])
    y_train, y_val = train["is_fraud"].to_numpy(), val["is_fraud"].to_numpy()
    X_train, X_val = pre.transform(train[features]), pre.transform(val[features])

    model = fit_lgbm(X_train, y_train, X_val, y_val)
    raw_val = model.predict_proba(X_val)[:, 1]
    calibrator = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(raw_val, y_val)
    cal_val = calibrator.predict(raw_val)

    return FraudModel(
        name=name, features=list(features), preprocessor=pre, model=model, calibrator=calibrator,
        raw_threshold=best_f1_threshold(y_val, raw_val),
        tier_high=best_f1_threshold(y_val, cal_val),
        tier_medium=recall_threshold(y_val, cal_val, 0.95),
        info={"trees": int(model.best_iteration_), "train_rows": len(train), "validation_rows": len(val)},
    )


def tier_table(tiers: np.ndarray, y_true: np.ndarray) -> pd.DataFrame:
    t = pd.DataFrame({"tier": tiers, "fraud": y_true}).groupby("tier").agg(
        transactions=("fraud", "size"), fraud_cases=("fraud", "sum")).reindex(TIERS[::-1]).fillna(0).astype(int)
    t["share_of_transactions_%"] = (t.transactions / t.transactions.sum() * 100).round(2)
    t["share_of_fraud_%"] = (t.fraud_cases / max(t.fraud_cases.sum(), 1) * 100).round(1)
    t["fraud_rate_in_tier_%"] = (t.fraud_cases / t.transactions.replace(0, np.nan) * 100).round(2)
    return t


def brier(y_true, scores) -> float:
    return float(brier_score_loss(y_true, scores))
