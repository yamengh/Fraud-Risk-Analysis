# Intelligent Financial Fraud Detection and Explainable Risk Analysis System

BSc Computer Science thesis project — University of Nyíregyháza
Author: Yamen Malek Hammoud · Supervisor: Vegera József

The system detects potentially fraudulent credit-card transactions, turns model outputs into **calibrated risk
scores and Low / Medium / High risk tiers**, and **explains every score with SHAP**. A Streamlit dashboard lets an
analyst review transactions and assess new ones.

> Scores are risk indicators for an analyst, not proof of fraud. All experiments use the **synthetic** Sparkov
> dataset; results on real bank data would be expected to be lower.

![Dashboard](reports/figures/dashboard_review.png)

## Results at a glance (test period 21 Jun – 31 Dec 2020)

| Model | Features | PR-AUC | ROC-AUC | Precision | Recall | F1 |
|---|---|---:|---:|---:|---:|---:|
| **Model B (primary)** | 8 — without city population and age | **0.838** | 0.995 | 0.814 | 0.732 | 0.771 |
| Model A (benchmark) | all 10 | 0.893 | 0.997 | 0.891 | 0.790 | 0.837 |

* Both are class-weighted LightGBM models; thresholds and calibration are chosen on the validation period only.
* Model B is the primary, more conservative model: it does not rely on demographic attributes (age is sensitive, and
  in this synthetic dataset city population and date of birth together identify every customer). Model A is kept as
  a performance benchmark.
* With Model B, reviewing the High and Medium tiers (1.1 % of transactions) covers 92.3 % of all fraud.
* **Unseen cardholders** (`notebooks/04_unseen_cardholders.ipynb`): with 20 % of cardholders held out completely
  (5 repetitions), neither model loses performance on new customers (Model B PR-AUC 0.836 seen vs 0.844 unseen;
  Model A 0.891 vs 0.899). Within this synthetic dataset, this is good evidence that Model A's advantage is not simply
  due to memorising individual cardholders; the result is not generalised beyond the dataset.

## Documentation

Detailed documentation is in [`docs/`](docs/README.md): project brief, dataset comparison, data and features,
methodology, results, architecture, dashboard guide, testing, decisions log and glossary.

## Project structure

```
app/dashboard.py              Streamlit dashboard
src/features.py               loading and feature engineering (past-only card-history features)
src/pipeline.py               training, calibration, thresholds, risk tiers, evaluation
src/train.py                  trains the final models and prepares the dashboard data
src/architecture_diagram.py   draws the architecture figure
notebooks/01_eda.ipynb                    exploratory analysis of Sparkov and PaySim
notebooks/02_modeling.ipynb               model comparison, calibration, risk tiers, SHAP
notebooks/03_ablation.ipynb               ablation without city population and age
notebooks/04_unseen_cardholders.ipynb     evaluation on held-out cardholders
tests/                        unit tests (pytest)
docs/                         project documentation
reports/                      result tables (CSV/JSON) and figures
```

## Setup

Requires Python 3.12.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

### Data

The data is not stored in the repository. Download it from Kaggle (a free account and an
[API token](https://www.kaggle.com/settings) are needed):

```bash
kaggle datasets download -d kartik2112/fraud-detection -p data/raw/sparkov --unzip
# only needed for the dataset comparison in notebook 01:
kaggle datasets download -d ealaxi/paysim1 -p data/raw/paysim --unzip
```

Alternatively download the files manually from
<https://www.kaggle.com/datasets/kartik2112/fraud-detection> and place `fraudTrain.csv` and `fraudTest.csv` in
`data/raw/sparkov/`.

## Reproduce the results

```bash
python -m src.train        # trains Model B and Model A (~2 min), writes models/, reports/final_*.csv and dashboard data
python -m pytest           # 17 unit tests
```

The notebooks reproduce the full analysis (run them top to bottom with the project's Python environment):

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/01_eda.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/02_modeling.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/03_ablation.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/04_unseen_cardholders.ipynb
```

All random seeds are fixed, so the results are reproducible.

## Run the dashboard

```bash
python -m src.train                 # once, if not done yet
streamlit run app/dashboard.py
```

Pages: **Overview** (metrics, risk tiers), **Review transactions** (filter by tier, SHAP explanation per
transaction), **Assess a new transaction** (enter a transaction for an existing card), **About the model**
(features, raw vs calibrated thresholds, limitations).

## Method summary

* **Data:** Sparkov synthetic credit-card transactions, 1,852,394 rows, 9,651 fraud (0.52 %), 2019–2020.
* **Features:** amount, merchant category, hour, weekday, customer–merchant distance and three card-history features
  computed from the card's *earlier* transactions only (amount ÷ card's previous average, hours since previous
  transaction, transactions in the last 24 h). Personal data and gender are not used.
* **Split:** chronological — train 1 Jan 2019 – 20 Mar 2020, validation 21 Mar – 21 Jun 2020, test 21 Jun – 31 Dec 2020.
* **Model:** LightGBM with class weighting (`scale_pos_weight`), early stopping on validation PR-AUC.
* **Scores:** the raw model score (not a probability) is calibrated with isotonic regression; risk tiers are defined
  on the calibrated probability (High = F1-optimal threshold, Medium = threshold capturing 95 % of validation fraud).
* **Explanations:** SHAP TreeExplainer, global and per transaction.

## Limitations

* Synthetic data with very clean patterns (e.g. night-time fraud, an upper bound on fraud amounts).
* The same validation period is used for early stopping, threshold selection and calibration.
* SHAP explains the model's reasoning, not causal relationships.
