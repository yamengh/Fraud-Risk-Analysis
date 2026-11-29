# 07 — Dashboard guide

The dashboard is a **Streamlit** web application that runs locally in the browser. It uses **Model B** (the primary model).

## Starting it

The models and dashboard data must exist first (once):

```bash
python -m src.train
```

Then start the dashboard:

```bash
python -m streamlit run app/dashboard.py
```

The browser opens at `http://localhost:8501`. Stop it with `Ctrl + C` in the terminal.

## Pages

Choose a page in the left sidebar.

### 1. Overview

![Overview](../reports/figures/dashboard_overview.png)

* **Key numbers** for the test period: transactions, actual fraud cases, PR-AUC, precision, recall.
* **Risk-tier table:** how many transactions and fraud cases fall into High, Medium and Low.
* **Coverage message:** e.g. "Reviewing only High and Medium (1.11 % of transactions) covers 92.3 % of all fraud cases."
* **Charts** of high-risk alerts by category and by hour.
* **Comparison** of Model B with the benchmark Model A.

### 2. Review transactions

![Review](../reports/figures/dashboard_review.png)

1. **Filter** by risk tier (default: High), merchant category and actual label (the label comes from the dataset and is shown only for evaluation).
2. The **table** lists the 300 matching transactions with the highest risk.
3. **Select** a transaction to see:
   * the **risk tier** (colour-coded), the **calibrated fraud probability** and the **raw model score** (marked as *not* a probability),
   * a **SHAP waterfall chart** — red bars push towards fraud, blue bars towards legitimate,
   * the **main factors** increasing and decreasing the risk, in plain language (e.g. "Amount is 22.59× this card's average"),
   * the card's **previous 10 transactions** (expandable).

### 3. Assess a new transaction

![Assess](../reports/figures/dashboard_assess.png)

Enter a new transaction for an **existing card**: card, merchant category, date, time, amount and distance.
The card-history features are computed from that card's transactions **before** the chosen time — exactly as in training —
and the result shows the tier, probability, raw score and explanation.

Only existing cards can be used, because the model needs the card's history to judge whether the transaction is unusual.

### 4. About the model

Features used, training periods, the two score scales with their thresholds (raw alert threshold vs calibrated tier
thresholds) and the limitations.

## How to read a result

| You see | Meaning |
|---|---|
| Tier **High** | Review first — about 8 in 10 such transactions were fraud in the test period |
| Tier **Medium** | Worth checking — about 1 in 10 were fraud |
| Tier **Low** | Normal — about 3 in 10,000 were fraud |
| Calibrated probability 91.6 % | Estimated chance that this transaction is fraud |
| Raw score 0.999 | Internal model output; do not read it as a probability |
| Red SHAP bar "Amount $850" | The amount increased the risk |

A score is a **risk indicator for the analyst, not proof of fraud**. The data is synthetic.
