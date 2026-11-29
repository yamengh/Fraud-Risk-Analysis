# 02 — Dataset comparison

Real bank transactions are confidential, so the project uses a **public, labelled** dataset (each transaction is marked
fraud or legitimate). Three candidates were compared; the supervisor suggested PaySim or Sparkov.

## Selection criteria (from the supervisor)

1. Clear, **interpretable features** — needed so that explanations mean something to a person
2. Enough **fraudulent and legitimate** transactions
3. **Realistic class imbalance** (fraud is rare)
4. **Manageable size** for a laptop
5. **Suitable for explainable ML**

Additional checks: time information (for a time-based split), documentation, licence, known problems.

## Candidates

### Sparkov — synthetic credit-card transactions ✅ selected

* **Source:** [Kaggle: kartik2112/fraud-detection](https://www.kaggle.com/datasets/kartik2112/fraud-detection), generated with the Sparkov data generator
* **Size:** 1,852,394 transactions, 9,651 fraud (**0.52 %**), 999 cards, 693 merchants, 14 categories
* **Period:** 1 Jan 2019 – 31 Dec 2020, delivered as a time-ordered train file and test file
* **Features:** named and understandable — amount, merchant, category, time, customer age/job/location, merchant location
* **Quality:** no missing values, no duplicate transaction IDs
* **Problems:** fully simulated; some patterns are unrealistically clean (fraud mostly at night, no fraud above ~$1,376);
  contains (synthetic) personal data that must not be given to the model

### PaySim — synthetic mobile-money transfers ❌ not selected

* **Source:** [Kaggle: ealaxi/paysim1](https://www.kaggle.com/datasets/ealaxi/paysim1); simulator described by Lopez-Rojas et al. (2016)
* **Size:** 6,362,620 transactions, 8,213 fraud (**0.13 %**), ~31 days in hourly steps
* **Features:** transaction type, amount, sender and recipient balances before and after
* **Findings from our analysis:**
  * fraud occurs **only** in `TRANSFER` and `CASH_OUT`
  * **simulator shortcut:** in **97.8 %** of fraud cases the amount equals the sender's entire starting balance, versus
    **0.00 %** of legitimate transactions — a model would detect fraud by spotting this artefact instead of realistic behaviour
  * the post-transaction balances would not be available before a transaction is executed
  * the built-in rule `isFlaggedFraud` catches only **16 of 8,213** fraud cases (0.19 %)
  * almost every account appears only once, so card/account history features are impossible

### IEEE-CIS — real e-commerce transactions ❌ not selected

* **Source:** [Kaggle competition, 2019](https://www.kaggle.com/competitions/ieee-fraud-detection) (Vesta Corporation)
* **Not analysed locally** — assessed from its published description
* **Problem:** hundreds of columns are encoded or engineered with undisclosed meaning (e.g. `C1–C14`, `V1–V339`).
  An explanation like "feature V258 increased the risk" is useless to an analyst, which conflicts with the thesis goal.
  The files are also large and subject to competition rules.

## Summary

| Criterion | Sparkov | PaySim | IEEE-CIS |
|---|---|---|---|
| Interpretable features | ✅ very good | ✅ good | ❌ many hidden meanings |
| Enough fraud cases | ✅ 9,651 | ✅ 8,213 | ✅ |
| Realistic imbalance | ✅ 0.52 % | ✅ 0.13 % | ✅ |
| Manageable size | ✅ 1.85 M rows | ⚠️ 6.4 M rows | ⚠️ large, many columns |
| Suitable for explainable ML | ✅ | ❌ shortcut in balances | ❌ |
| Time information / card history | ✅ timestamps, 999 cards with long histories | ⚠️ hourly steps, accounts appear once | ⚠️ relative time only |

**Decision:** Sparkov ([D-004](09_DECISIONS_LOG.md#d-004--sparkov-selected-as-the-dataset)) — approved by the supervisor on
the condition that the limitations of synthetic data are clearly acknowledged.

Analysis: [`notebooks/01_eda.ipynb`](../notebooks/01_eda.ipynb) · summary table: [`reports/eda_summary.csv`](../reports/eda_summary.csv)
