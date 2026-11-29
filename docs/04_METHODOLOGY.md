# 04 — Methodology

How the models were trained, chosen and evaluated. Implementation: [`src/pipeline.py`](../src/pipeline.py),
notebooks [`02`](../notebooks/02_modeling.ipynb), [`03`](../notebooks/03_ablation.ipynb), [`04`](../notebooks/04_unseen_cardholders.ipynb).

## 1. Chronological split

The model must learn from the **past** and be tested on the **future**, as in real life. A random split would mix
future transactions into training and give over-optimistic results.

| Split | Period (exact timestamps) | Transactions | Fraud | Fraud rate | Used for |
|---|---|---:|---:|---:|---|
| Train | 1 Jan 2019 00:00:18 – 20 Mar 2020 23:58:44 | 1,070,966 | 6,250 | 0.584 % | learning |
| Validation | 21 Mar 2020 00:00:20 – 21 Jun 2020 12:13:37 | 225,709 | 1,256 | 0.556 % | early stopping, thresholds, calibration, model choice |
| Test | 21 Jun 2020 12:14:25 – 31 Dec 2020 23:59:34 | 555,719 | 2,145 | 0.386 % | final results only |

* The test set is exactly the provided `fraudTest.csv`, untouched.
* Validation = the last three months of `fraudTrain.csv`.
* Boundaries were checked: no overlap.
* **Limitation** (pointed out by the supervisor): the same validation period is used for early stopping, threshold
  selection and calibration, so validation numbers are slightly optimistic. Test numbers are not affected.

## 2. Models compared

| Model | Role | Settings |
|---|---|---|
| Dummy classifier | Sanity check — always says "legitimate" | — |
| Logistic Regression | Simple, interpretable baseline | balanced class weights; one-hot category/hour/weekday; log-transform + scaling |
| Random Forest | Many decision trees voting | 200 trees, min. 5 samples per leaf, balanced class weights |
| LightGBM | Gradient-boosted trees (trees built one after another, each fixing the previous errors) | up to 3,000 trees, learning rate 0.05, 63 leaves, 80 % row/column sampling, early stopping after 100 rounds without improvement |
| LightGBM (weighted) | Same, with class weighting | `scale_pos_weight` = legitimate ÷ fraud in training |

## 3. Class imbalance

Fraud is 0.5 % of the data, so a model could ignore it. Solution: **class weights** — mistakes on fraud cases count
more during training (about 170× in the weighted LightGBM). Weights are used **only in training**; validation and test
keep their real fraud rate. No resampling (e.g. SMOTE) was used: weights keep all real transactions and are supported
directly by the models.

## 4. Metrics

| Metric | Question it answers |
|---|---|
| **Precision** | Of the transactions flagged as fraud, how many really are fraud? |
| **Recall** | Of all real fraud, how much did we catch? |
| **F1** | Balance of precision and recall |
| **ROC-AUC** | How well the model ranks fraud above legitimate, over all thresholds |
| **PR-AUC** (average precision) | Same idea, but focused on the rare fraud class — **main metric** |
| **Confusion matrix** | Counts of TP (caught fraud), FP (false alarms), FN (missed fraud), TN (correctly passed) |

Accuracy is reported only to show that it is misleading. PR-AUC is the main metric because with rare fraud, ROC-AUC can
look excellent even when there are many false alarms.

## 5. Thresholds and model selection

A model outputs a score between 0 and 1; to raise an alert we need a **threshold**.

* For each model, the threshold that gives the best **F1 on validation** is chosen and then applied unchanged to test.
* The model with the best **validation PR-AUC** is selected.
* The test set is never used to choose anything.

## 6. Raw scores, calibration and risk tiers

Two scales are kept strictly apart (as requested by the supervisor):

| Scale | What it is | Thresholds on this scale |
|---|---|---|
| **Raw model score** | LightGBM output. Because of class weighting it is inflated — **not a probability**. | Alert threshold (F1-optimal): Model B **0.975**, Model A 0.969 |
| **Calibrated probability** | Raw score passed through **isotonic regression** fitted on validation. Estimates the real chance of fraud. | Risk tiers (below) |

**Calibration** = adjusting scores so that "0.8" really means "about 80 % of such transactions are fraud". Isotonic
regression learns a non-decreasing mapping from raw score to observed fraud rate. Checked with a **reliability curve**
and the **Brier score** (average squared error of the probabilities; lower is better).

**Risk tiers** (on the calibrated probability, thresholds chosen on validation):

| Tier | Rule | Model B threshold | Model A threshold |
|---|---|---:|---:|
| High | ≥ F1-optimal calibrated threshold | 0.476 | 0.500 |
| Medium | ≥ highest threshold that still catches 95 % of validation fraud | 0.037 | 0.054 |
| Low | everything else | — | — |

The idea: an analyst can only check a limited number of transactions, so the tiers say which ones to check first.

## 7. Explainability with SHAP

**SHAP** gives every feature a contribution to a single prediction (in log-odds; positive = pushes towards fraud,
negative = towards legitimate). The contributions add up to the difference between this prediction and the average one.

* **Global:** average absolute contribution over 5,000 test transactions → which features matter most overall.
* **Local:** contributions for one transaction → why *this* transaction got its score (waterfall chart).

SHAP explains how the **model** reasons, not what causes fraud in reality.

## 8. Ablation: Model A vs Model B

SHAP ranked `city_pop` and `age` highly. In this synthetic data, `city_pop` + date of birth **uniquely identify all 999
cards**, so the model *might* be recognising customers. The **ablation** removes these two features and retrains the
selected model with everything else identical:

* **Model A** — all 10 features (benchmark)
* **Model B** — without `city_pop` and `age` (primary, as recommended by the supervisor)

## 9. Unseen-cardholder evaluation

908 of the 999 cards appear in both training and test, so the normal test mostly measures **future transactions of
known customers**. To test **new customers**:

1. Randomly hold out **20 % of cardholders** (199 cards) completely — none of their transactions are used in training or validation.
2. Train Model A and Model B on the other 80 % with the same chronological procedure.
3. Evaluate on the test period separately for **seen** and **unseen** cardholders.
4. Repeat with **5 different random selections**; report mean ± standard deviation.

## 10. Reproducibility

* Fixed random seeds everywhere; re-running gives identical numbers (the ablation notebook reproduces notebook 02 exactly).
* One shared module ([`src/pipeline.py`](../src/pipeline.py)) is used by the training script, the experiments and the dashboard.
* Commands: see the [main README](../README.md).
