# 05 — Results

All numbers are from the test period (21 Jun – 31 Dec 2020) unless stated otherwise.
Source files: [`reports/`](../reports/).

## 1. Model comparison

All ten features, threshold chosen on validation ([`model_results.csv`](../reports/model_results.csv)):

| Model | Val. PR-AUC | Precision | Recall | F1 | ROC-AUC | PR-AUC | TP | FP | FN | TN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Dummy (always legitimate) | 0.006 | 0.000 | 0.000 | 0.000 | 0.500 | 0.004 | 0 | 0 | 2,145 | 553,574 |
| Logistic Regression | 0.298 | 0.265 | 0.482 | 0.342 | 0.931 | 0.243 | 1,034 | 2,875 | 1,111 | 550,699 |
| Random Forest | 0.932 | 0.805 | 0.831 | 0.818 | 0.996 | 0.888 | 1,783 | 431 | 362 | 553,143 |
| LightGBM | 0.934 | 0.865 | 0.787 | 0.824 | 0.997 | 0.882 | 1,688 | 264 | 457 | 553,310 |
| **LightGBM (weighted)** | **0.943** | **0.891** | **0.790** | **0.837** | **0.997** | **0.893** | 1,694 | 207 | 451 | 553,367 |

**What this shows**

* The dummy model is **99.6 % accurate but catches zero fraud** → accuracy is meaningless here.
* Logistic regression is weak: fraud depends on *combinations* (large amount **and** night **and** certain categories), which a linear model cannot represent.
* Tree models are much stronger. **Weighted LightGBM** has the best validation PR-AUC and was selected; it catches 79 % of fraud, and 89 % of its alerts are real fraud.
* ROC-AUC is above 0.99 for all tree models — it barely separates them, which is why PR-AUC is the main metric.

Figures: [`model_pr_roc_curves.png`](../reports/figures/model_pr_roc_curves.png), [`model_confusion_matrices_all.png`](../reports/figures/model_confusion_matrices_all.png)

## 2. Explanations (SHAP)

**Global** — most influential features of the selected model (all features): amount (1.59), amount vs card average (0.64),
city population (0.63), hour (0.47), several categories, age (0.39), card transactions in 24 h (0.36).

**Local examples**

| Case | Transaction | Main reasons given by SHAP |
|---|---|---|
| Caught fraud | $6.60 gas/transport at 03:56; 0.01× the card's usual amount; 3rd transaction in 24 h | category, unusually *small* amount for this card, night hour — looks like a "card-testing" charge |
| False alarm | legitimate $1,297.79 online purchase at 23:14; 22.6× the card's usual amount; 8 transactions in 24 h | large amount, unusual for the card, late hour — it genuinely looks like fraud |

The false alarm shows why a score is a **risk indicator, not proof**.

Figures: [`shap_global_importance.png`](../reports/figures/shap_global_importance.png), [`shap_beeswarm.png`](../reports/figures/shap_beeswarm.png), [`shap_local_true_positive.png`](../reports/figures/shap_local_true_positive.png)

## 3. Ablation: Model A vs Model B

`city_pop` alone belongs to exactly one card for 800 of its 891 values; `city_pop` + date of birth identify **all 999 cards**.
Results ([`ablation_results.csv`](../reports/ablation_results.csv), [`final_models.csv`](../reports/final_models.csv)):

| Weighted LightGBM | Val. PR-AUC | Test PR-AUC | ROC-AUC | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|
| A — all 10 features (benchmark) | 0.943 | 0.893 | 0.997 | 0.891 | 0.790 | 0.837 |
| **B — without city_pop and age (primary)** | 0.892 | **0.838** | 0.995 | 0.814 | 0.732 | 0.771 |

* Removing the two features costs **0.055 PR-AUC** and **0.066 F1**.
* Model B relies more on **behaviour**: amount vs card average becomes clearly the 2nd feature (SHAP 0.64 → 1.12), followed by categories, hour and time since the previous transaction.

Figure: [`ablation_shap_ranking.png`](../reports/figures/ablation_shap_ranking.png)

## 4. Calibration and risk tiers

**Calibration** (Brier score, lower is better): Model B 0.00338 → **0.00130**; Model A 0.00247 → 0.00097.
The raw weighted scores strongly over-estimate fraud; after isotonic calibration they follow the observed fraud rates.

**Risk tiers of Model B** ([`final_risk_tiers.csv`](../reports/final_risk_tiers.csv)):

| Tier | Transactions | Share of all | Fraud cases | Share of all fraud | Fraud rate in tier |
|---|---:|---:|---:|---:|---:|
| High | 1,930 | 0.35 % | 1,571 | 73.2 % | 81.4 % |
| Medium | 4,264 | 0.77 % | 409 | 19.1 % | 9.6 % |
| Low | 549,525 | 98.89 % | 165 | 7.7 % | 0.03 % |

**Reviewing only High + Medium (1.11 % of transactions) covers 92.3 % of all fraud.**
(Model A: 0.70 % of transactions covers 91.7 % of fraud.)

Figure: [`calibration_curve.png`](../reports/figures/calibration_curve.png)

## 5. Unseen cardholders

20 % of cardholders held out completely, 5 repetitions, mean ± standard deviation
([`unseen_cardholders_summary.csv`](../reports/unseen_cardholders_summary.csv)):

| Model | Cardholders | PR-AUC | Precision | Recall | F1 |
|---|---|---:|---:|---:|---:|
| A (all features) | seen | 0.891 ± 0.005 | 0.866 ± 0.025 | 0.799 ± 0.013 | 0.831 ± 0.008 |
| | unseen | 0.899 ± 0.026 | 0.863 ± 0.054 | 0.811 ± 0.021 | 0.835 ± 0.033 |
| B (without city_pop, age) | seen | 0.836 ± 0.010 | 0.825 ± 0.031 | 0.721 ± 0.026 | 0.769 ± 0.007 |
| | unseen | 0.844 ± 0.031 | 0.829 ± 0.065 | 0.727 ± 0.026 | 0.773 ± 0.031 |

**What this shows**

* **Neither model gets worse on new customers** — the differences are smaller than the variation between repetitions.
* Model A keeps its advantage on new customers. Within this dataset, this is good evidence that its extra accuracy is
  **not simply memorisation of individual cardholders**. In this
  synthetic data, city population and age carry fraud information that transfers between customers (the generator links
  customer profiles to fraud; the EDA also showed different fraud rates by age group).
* Model B still stays primary: it does not depend on demographic attributes (age is sensitive), and such
  generator-specific links cannot be assumed for real customers. The cost of this choice is about 0.05 PR-AUC.
* **Caution:** the held-out cardholders come from the same simulator as the training data, so these conclusions apply to
  the Sparkov data only and are **not generalised beyond the dataset** (e.g. to real customers).

Figure: [`unseen_cardholders.png`](../reports/figures/unseen_cardholders.png)

## 6. Answers to the research questions

| | Answer |
|---|---|
| RQ1 | Class-weighted LightGBM performed best; tree ensembles clearly beat logistic regression. |
| RQ2 | Calibrated probabilities + tiers: 1.1 % of transactions (High + Medium) contain 92.3 % of fraud (Model B). |
| RQ3 | Mostly behaviour (amount, amount vs card's usual, hour, category); the full model also relies strongly on two customer attributes, which led to Model B. |
| RQ4 | Within this synthetic dataset, both models perform as well on unseen cardholders as on known ones; not generalised beyond the dataset. |

## 7. Limitations

* **Synthetic data** with very clean patterns → real-world performance would be lower.
* **Shared validation period** for early stopping, thresholds and calibration.
* **Mild temporal shift:** fraud rate 0.58 % in training vs 0.39 % in test.
* **SHAP shows the model's reasoning**, not real causes of fraud.
* Labels are assumed complete and immediately available (in reality, fraud is often confirmed later).
