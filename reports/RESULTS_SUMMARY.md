# Results Summary — for the Thesis I progress report

All numbers come from the downloaded data and the executed notebooks:
`notebooks/01_eda.ipynb` (exploration) and `notebooks/02_modeling.ipynb` (models, risk scoring, SHAP).

## 1. Dataset

| Item | Value |
|---|---|
| Selected dataset | Sparkov — "Credit Card Transactions Fraud Detection Dataset" (Kaggle) |
| Source | https://www.kaggle.com/datasets/kartik2112/fraud-detection |
| Nature | Synthetic card transactions generated with the Sparkov data generator |
| Total records | 1,852,394 |
| Fraudulent | 9,651 (0.521 %) |
| Legitimate | 1,842,743 |
| Original columns | 22 (+ label) |
| Missing values | 0 |
| Duplicate transaction IDs | 0 |
| Period | 1 Jan 2019 – 31 Dec 2020 |
| Entities | 999 cards, 693 merchants, 14 categories |

**Rejected candidates**
- **PaySim** (https://www.kaggle.com/datasets/ealaxi/paysim1): 6,362,620 records, 8,213 fraud (0.129 %), fraud only in TRANSFER and CASH_OUT. Balance columns leak the label: in 97.8 % of fraud cases the amount equals the full origin balance vs 0.00 % of legitimate ones. The built-in rule `isFlaggedFraud` catches only 16 of 8,213 frauds (0.19 %).
- **IEEE-CIS**: not downloaded; rejected because many features are anonymized, which conflicts with the explainability goal (also the supervisor's view).

## 2. EDA findings (Sparkov)

- Fraud amounts are much higher: median $390 vs $47 for legitimate; no fraud exceeds about $1,376 (likely a generator limit).
- Highest fraud rates by category: shopping_net 1.59 %, misc_net 1.30 %, grocery_pos 1.27 %; lowest: health_fitness / home about 0.15 %.
- Fraud is concentrated at night: about 2.6 % at 22:00–23:59 and about 1.3 % at 00:00–03:59, vs about 0.1 % during the day.
- Card behaviour: a fraudulent transaction is a median 5.2× the card's previous average amount (legitimate: 0.67×) and occurs a median 1.4 h after the card's previous transaction (legitimate: 4.4 h).
- Customer–merchant distance shows no difference (the generator places merchants randomly).
- Limitation: synthetic data with very clean patterns, so scores will be higher than on real bank data.

Figures: `reports/figures/sparkov_*.png`, `paysim_*.png`.

## 3. Features and preprocessing

Model features (10): amount, merchant category, hour, day of week, card holder age, city population, customer–merchant distance, **amount ÷ card's previous average**, **hours since card's previous transaction**, **card transactions in last 24 h**.
The last three are engineered from the card's *earlier* transactions only (available at decision time).

Removed: names, street, card number, transaction ID, merchant name, job, city/state/zip, raw coordinates, date of birth (replaced by age), and **gender** (sensitive attribute, excluded on purpose).

Preprocessing is fitted on the training split only. Trees: one-hot category. Logistic regression: one-hot category/hour/weekday, log-transform of skewed values, standardisation.

## 4. Chronological split

| Split | Period | Transactions | Fraud | Fraud rate |
|---|---|---:|---:|---:|
| Train | 2019-01-01 – 2020-03-20 | 1,070,966 | 6,250 | 0.584 % |
| Validation | 2020-03-21 – 2020-06-21 | 225,709 | 1,256 | 0.556 % |
| Test | 2020-06-21 – 2020-12-31 | 555,719 | 2,145 | 0.386 % |

Exact boundaries (verified, no overlap): train 2019-01-01 00:00:18 – 2020-03-20 23:58:44; validation 2020-03-21 00:00:20 – 2020-06-21 12:13:37; test 2020-06-21 12:14:25 – 2020-12-31 23:59:34.

Validation is used for early stopping, threshold selection and calibration. Test is used only for final reporting.

## 5. Models and results (test split)

Threshold per model = the one maximising F1 on validation, then applied unchanged to test.
Class imbalance is handled with class weights during training only.

| Model | Imbalance handling | Precision | Recall | F1 | ROC-AUC | PR-AUC | TP | FP | FN | TN |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Dummy (majority) | — | 0.000 | 0.000 | 0.000 | 0.500 | 0.004 | 0 | 0 | 2,145 | 553,574 |
| Logistic Regression | balanced weights | 0.265 | 0.482 | 0.342 | 0.931 | 0.243 | 1,034 | 2,875 | 1,111 | 550,699 |
| Random Forest | balanced weights | 0.805 | 0.831 | 0.818 | 0.996 | 0.888 | 1,783 | 431 | 362 | 553,143 |
| LightGBM | none | 0.865 | 0.787 | 0.824 | 0.997 | 0.882 | 1,688 | 264 | 457 | 553,310 |
| **LightGBM (weighted)** | scale_pos_weight | **0.891** | **0.790** | **0.837** | **0.997** | **0.893** | 1,694 | 207 | 451 | 553,367 |

- The dummy model has **99.6 % accuracy but catches no fraud**, which is why accuracy is not used.
- **Selected model: LightGBM (weighted)**, chosen by the highest validation PR-AUC (0.943).
- Logistic regression is far weaker: fraud depends on combinations (amount × category × hour) that a linear model cannot capture well.
- Training time: LR 7 s, RF 250 s, LightGBM 12–20 s.

Full table (validation and test): `reports/model_results.csv`. Figures: `model_pr_roc_curves.png`, `model_confusion_matrices.png`.

## 6. Risk scoring

**Calibration** (isotonic, fitted on validation): Brier score on test fell from 0.00247 (raw) to **0.00097** (calibrated). The raw weighted model strongly over-estimates probabilities; after calibration the scores roughly match observed fraud rates. Figure: `calibration_curve.png`.

**Risk tiers** (thresholds on the calibrated score, chosen on validation: High ≥ 0.50, Medium ≥ 0.054):

| Tier | Transactions | Share of all | Fraud cases | Share of all fraud | Fraud rate in tier |
|---|---:|---:|---:|---:|---:|
| High | 1,901 | 0.34 % | 1,694 | 79.0 % | 89.1 % |
| Medium | 2,010 | 0.36 % | 274 | 12.8 % | 13.6 % |
| Low | 551,808 | 99.3 % | 177 | 8.3 % | 0.03 % |

Interpretation: by reviewing only **0.7 % of transactions** (High + Medium), an analyst would see **91.7 % of all fraud** (1,968 of 2,145).

## 7. Explainability (SHAP, LightGBM weighted)

Global importance (mean |SHAP|, 5,000 test transactions): amount 1.59 › amount vs card average 0.64 › city population 0.63 › hour 0.47 › category shopping_pos 0.47 › category home 0.41 › category entertainment 0.40 › age 0.39 › card transactions in 24 h 0.36.

Local examples (figures `shap_local_true_positive.png`, `shap_local_false_alarm.png`):
- **Caught fraud**: $6.60 gas_transport payment at 03:56, only 0.01× the card's usual amount, 3rd card transaction in 24 h. Main drivers: category, the unusually *small* amount relative to the card, the night hour. This resembles a "card-testing" pattern (small trial charge).
- **False alarm**: $1,297.79 online shopping at 23:14, 22.6× the card's usual amount, 8 transactions in 24 h. It looks very much like fraud, which illustrates why scores are risk indicators, not proof.

Figures: `shap_global_importance.png`, `shap_beeswarm.png`.

## 8. Issues and limitations found

1. **Synthetic data**: near-perfect ROC-AUC (0.997) reflects how learnable the generator's patterns are; real-world performance would be lower.
2. **city_pop and age act partly as customer identifiers** — see the ablation below.
3. Validation is used for early stopping, threshold selection and calibration together; the untouched test split keeps the final numbers fair.
4. The fraud rate in the test period (0.39 %) is lower than in training (0.58 %), a mild temporal shift.

## 8b. Ablation: without city_pop and age (`notebooks/03_ablation.ipynb`)

Identifiability: city_pop alone is unique to one card for 800 of 891 values; (city_pop, date of birth) uniquely identifies all 999 cards; 908 cards appear in both train and test periods.

| Weighted LightGBM | Val PR-AUC | Test PR-AUC | Test ROC-AUC | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|
| A: all 10 features | 0.943 | 0.893 | 0.997 | 0.891 | 0.790 | 0.837 |
| B: without city_pop and age | 0.892 | 0.838 | 0.995 | 0.814 | 0.732 | 0.771 |

- A reproduces notebook 02 exactly (deterministic pipeline).
- Removing the features costs 0.055 test PR-AUC and 0.066 F1, so part of the performance relies on customer-identifying information.
- In B, `amt_vs_card_avg` becomes clearly the second feature (mean |SHAP| 0.64 → 1.12), followed by category, hour and hours_since_prev: more behaviour-based explanations.
- Final choice between A and B is open (question to supervisor).

Files: `reports/ablation_results.csv`, `reports/ablation_shap_ranking.csv`, figures `ablation_shap_ranking.png`, `model_confusion_matrices_all.png`, `architecture.png` (from `src/architecture_diagram.py`).

## 9. Environment

Python 3.12; pandas 3.1, scikit-learn 1.9, LightGBM 4.7, SHAP 0.54 (`requirements.txt`). The trained pipeline is saved at `models/fraud_model.joblib` for the prototype.

## 10. Final models and unseen-cardholder evaluation (after supervisor feedback, 29 Nov 2026)

Supervisor recommendation: Model B (without city_pop and age) = primary, Model A = benchmark. Trained by `python -m src.train`
(results in `reports/final_models.csv`, `final_risk_tiers.csv`, `final_models.json`).

Model B, test: PR-AUC 0.838, ROC-AUC 0.995, precision 0.814, recall 0.732, F1 0.771; raw alert threshold 0.975 (raw scale);
tiers on calibrated scale: High ≥ 0.476, Medium ≥ 0.037. Brier raw 0.00338 → calibrated 0.00130.
Tiers: High 1,930 txns (0.35 %) with 1,571 fraud (73.2 %, rate 81.4 %); Medium 4,264 (0.77 %), 409 fraud (19.1 %);
Low 549,525 (98.89 %), 165 fraud (7.7 %). High + Medium = 1.11 % of transactions, 92.3 % of fraud.

Unseen cardholders (`notebooks/04_unseen_cardholders.ipynb`; 199 cards held out, 5 repetitions; mean ± std test PR-AUC):
Model A seen 0.891 ± 0.005, unseen 0.899 ± 0.026; Model B seen 0.836 ± 0.010, unseen 0.844 ± 0.031.
→ No loss on new customers; Model A's advantage persists for unseen customers — within this synthetic dataset, good evidence it is not simply memorisation of individuals (not generalised beyond the dataset) —
city_pop/age carry generator-specific fraud information. Model B stays primary (no demographic attributes).
