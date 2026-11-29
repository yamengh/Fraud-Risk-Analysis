"""Fraud risk analysis dashboard.

Run from the project root (after `python -m src.train`):   streamlit run app/dashboard.py
"""
import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.features import FEATURES, features_for_new_transaction  # noqa: E402

st.set_page_config(page_title="Fraud Risk Analysis", page_icon="🔎", layout="wide")

TIER_COLORS = {"High": "#C0392B", "Medium": "#E67E22", "Low": "#27AE60"}
WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


# ---------------------------------------------------------------- loading
@st.cache_resource
def load_models():
    return joblib.load(ROOT / "models" / "model_b.joblib"), joblib.load(ROOT / "models" / "model_a.joblib")


@st.cache_resource
def load_explainer(_model):
    return shap.TreeExplainer(_model.model)


@st.cache_data
def load_data():
    test = pd.read_parquet(ROOT / "data" / "processed" / "dashboard_test.parquet")
    history = pd.read_parquet(ROOT / "data" / "processed" / "card_history.parquet")
    results = pd.read_csv(ROOT / "reports" / "final_models.csv")
    return test, history, results


required = [ROOT / "models" / "model_b.joblib", ROOT / "data" / "processed" / "dashboard_test.parquet"]
if not all(p.exists() for p in required):
    st.error("Trained models or dashboard data not found. Run `python -m src.train` from the project root first.")
    st.stop()

model, benchmark = load_models()
explainer = load_explainer(model)
test, history, results = load_data()


# ---------------------------------------------------------------- explanation helpers
def describe(feature: str, value) -> str:
    """Human-readable description of one feature value."""
    if feature == "amt":
        return f"Amount ${value:,.2f}"
    if feature == "amt_vs_card_avg":
        return f"Amount is {value:.2f}× this card's average"
    if feature == "hour":
        return f"Time of day {int(value):02d}:00–{int(value):02d}:59"
    if feature == "day_of_week":
        return f"Day: {WEEKDAYS[int(value)]}"
    if feature == "hours_since_prev":
        return f"{value:.1f} h since the card's previous transaction"
    if feature == "card_txn_24h":
        return f"{int(value)} transaction(s) on this card in the last 24 h"
    if feature == "distance_km":
        return f"{value:.0f} km between card holder and merchant"
    if feature == "age":
        return f"Card holder age {value:.0f}"
    if feature == "city_pop":
        return f"City population {value:,.0f}"
    return f"{feature} = {value}"


def explain(row: pd.DataFrame):
    """SHAP explanation for one transaction, with the one-hot category columns merged into one contribution."""
    X = model.transform(row)
    sv = explainer(X)[0]
    names = list(X.columns)
    values = dict(zip(names, sv.values))
    contributions = {"category": sum(v for n, v in values.items() if n.startswith("category_"))}
    contributions.update({n: v for n, v in values.items() if not n.startswith("category_")})
    labels = {f: (f"Merchant category: {row['category'].iloc[0]}" if f == "category" else describe(f, row[f].iloc[0]))
              for f in contributions}
    return pd.Series(contributions), labels, float(sv.base_values)


def waterfall(contributions: pd.Series, labels: dict, base: float):
    order = contributions.abs().sort_values(ascending=False).index
    exp = shap.Explanation(values=contributions[order].to_numpy(), base_values=base,
                           feature_names=[labels[f] for f in order])
    plt.figure()
    shap.plots.waterfall(exp, max_display=9, show=False)
    fig = plt.gcf()
    fig.set_size_inches(8, 4.5)
    return fig


def show_assessment(row: pd.DataFrame, raw: float, prob: float, tier: str):
    c1, c2, c3 = st.columns(3)
    c1.markdown(f"<div style='font-size:0.9rem;color:gray'>Risk tier</div>"
                f"<div style='font-size:2rem;font-weight:700;color:{TIER_COLORS[tier]}'>{tier}</div>",
                unsafe_allow_html=True)
    c2.metric("Calibrated fraud probability", f"{prob:.1%}")
    c3.metric("Raw model score", f"{raw:.3f}", help="LightGBM output. Because of class weighting this is NOT a "
                                                    "probability; use the calibrated value to interpret risk.")

    contributions, labels, base = explain(row)
    up = contributions[contributions > 0].sort_values(ascending=False).head(3)
    down = contributions[contributions < 0].sort_values().head(3)
    left, right = st.columns([3, 2])
    with left:
        st.pyplot(waterfall(contributions, labels, base), clear_figure=True)
        st.caption("SHAP explanation (log-odds). Red bars push the score towards fraud, blue bars towards "
                   "legitimate. Explanations describe the model's reasoning, not proof of fraud.")
    with right:
        st.markdown("**Main factors increasing the risk**")
        st.markdown("\n".join(f"- {labels[f]}" for f in up.index) or "- none")
        st.markdown("**Main factors decreasing the risk**")
        st.markdown("\n".join(f"- {labels[f]}" for f in down.index) or "- none")


# ---------------------------------------------------------------- pages
PAGES = ["Overview", "Review transactions", "Assess a new transaction", "About the model"]
start_page = {"overview": 0, "review": 1, "assess": 2, "about": 3}.get(st.query_params.get("page", ""), 0)
page = st.sidebar.radio("Page", PAGES, index=start_page)
st.sidebar.caption("Model B (primary): weighted LightGBM without city population and age.\n\n"
                   "Data: Sparkov synthetic credit-card transactions. Scores are risk indicators, not proof of fraud.")

if page == "Overview":
    st.title("Fraud risk overview — test period (21 Jun – 31 Dec 2020)")
    r = results[(results.split == "test") & results.model.str.startswith("Model B")].iloc[0]
    k = st.columns(5)
    k[0].metric("Transactions", f"{len(test):,}")
    k[1].metric("Actual fraud cases", f"{int(test.is_fraud.sum()):,}")
    k[2].metric("PR-AUC", f"{r['PR-AUC']:.3f}")
    k[3].metric("Precision", f"{r['Precision']:.1%}")
    k[4].metric("Recall", f"{r['Recall']:.1%}")

    tiers = test.groupby("risk_tier").agg(transactions=("is_fraud", "size"), fraud_cases=("is_fraud", "sum"))
    tiers = tiers.reindex(["High", "Medium", "Low"])
    tiers["share of transactions"] = (tiers.transactions / tiers.transactions.sum()).map("{:.2%}".format)
    tiers["share of all fraud"] = (tiers.fraud_cases / tiers.fraud_cases.sum()).map("{:.1%}".format)
    tiers["fraud rate in tier"] = (tiers.fraud_cases / tiers.transactions).map("{:.2%}".format)
    st.subheader("Risk tiers")
    st.dataframe(tiers, width="stretch")
    reviewed = tiers.loc[["High", "Medium"]]
    st.info(f"Reviewing only High and Medium ({reviewed.transactions.sum() / len(test):.2%} of transactions) "
            f"covers {reviewed.fraud_cases.sum() / test.is_fraud.sum():.1%} of all fraud cases.")

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("High-risk alerts by category")
        st.bar_chart(test[test.risk_tier == "High"].category.value_counts())
    with c2:
        st.subheader("High-risk alerts by hour of day")
        st.bar_chart(test[test.risk_tier == "High"].hour.value_counts().sort_index())

    st.subheader("Primary model vs benchmark (test split)")
    comp = results[results.split == "test"].set_index("model")[["PR-AUC", "ROC-AUC", "Precision", "Recall", "F1"]]
    st.dataframe(comp.style.format("{:.3f}"), width="stretch")

elif page == "Review transactions":
    st.title("Review transactions")
    f1, f2, f3 = st.columns(3)
    tier_filter = f1.multiselect("Risk tier", ["High", "Medium", "Low"], default=["High"])
    cat_filter = f2.multiselect("Category", sorted(test.category.unique()))
    label_filter = f3.selectbox("Actual label (from the dataset, for evaluation)", ["All", "Fraud", "Legitimate"])
    view = test[test.risk_tier.isin(tier_filter)]
    if cat_filter:
        view = view[view.category.isin(cat_filter)]
    if label_filter != "All":
        view = view[view.is_fraud == (label_filter == "Fraud")]
    view = view.sort_values("risk_probability", ascending=False)
    st.caption(f"{len(view):,} transactions match; showing the 300 with the highest risk.")
    shown = view.head(300)
    table = shown[["trans_date_trans_time", "card", "category", "amt", "risk_probability", "risk_tier", "is_fraud"]]
    st.dataframe(table.rename(columns={"trans_date_trans_time": "time", "amt": "amount",
                                       "risk_probability": "probability", "is_fraud": "actual fraud"})
                 .style.format({"amount": "${:,.2f}", "probability": "{:.1%}"}), width="stretch", height=260)

    if len(shown):
        options = shown.index.tolist()
        choice = st.selectbox("Select a transaction to explain", options, format_func=lambda i: (
            f"{shown.at[i, 'trans_date_trans_time']:%Y-%m-%d %H:%M}  ·  {shown.at[i, 'card']}  ·  "
            f"{shown.at[i, 'category']}  ·  ${shown.at[i, 'amt']:,.2f}  ·  {shown.at[i, 'risk_probability']:.1%}"))
        row = test.loc[[choice]]
        t = row.iloc[0]
        st.subheader(f"{t.card} — {t.merchant.replace('fraud_', '')} ({t.category})")
        st.caption(f"{t.trans_date_trans_time:%A %d %B %Y, %H:%M:%S}  ·  amount ${t.amt:,.2f}  ·  "
                   f"actual label in dataset: {'FRAUD' if t.is_fraud else 'legitimate'}")
        show_assessment(row, t.raw_score, t.risk_probability, t.risk_tier)
        with st.expander("This card's previous 10 transactions"):
            past = history[(history.card == t.card) & (history.trans_date_trans_time < t.trans_date_trans_time)]
            st.dataframe(past.tail(10)[["trans_date_trans_time", "category", "amt"]].iloc[::-1], width="stretch")

elif page == "Assess a new transaction":
    st.title("Assess a new transaction")
    st.write("Enter a new transaction for an existing card. The card-history features are computed from the "
             "card's transactions **before** the chosen time, exactly as during training.")
    c1, c2 = st.columns(2)
    card = c1.selectbox("Card", sorted(history.card.unique()))
    card_hist = history[history.card == card]
    category = c2.selectbox("Merchant category", sorted(test.category.unique()))
    c3, c4, c5 = st.columns(3)
    date = c3.date_input("Date", value=pd.Timestamp("2020-12-31").date(),
                         min_value=pd.Timestamp("2019-01-01").date(), max_value=pd.Timestamp("2021-12-31").date())
    clock = c4.time_input("Time", value=pd.Timestamp("2020-12-31 23:30").time(), step=300)
    amount = c5.number_input("Amount (USD)", min_value=1.0, value=850.0, step=10.0)
    distance = st.slider("Distance between card holder and merchant (km)", 0, 150,
                         int(card_hist.distance_km.median()))
    when = pd.Timestamp.combine(date, clock)
    row = features_for_new_transaction(card_hist, when, amount, category, distance)
    raw = float(model.raw_score(row)[0])
    prob = float(model.calibrator.predict([raw])[0])
    tier = str(model.tier(np.array([prob]))[0])
    st.divider()
    show_assessment(row, raw, prob, tier)
    past = card_hist[card_hist.trans_date_trans_time < when]
    st.caption(f"Card history used: {len(past):,} earlier transactions, average amount ${past.amt.mean():,.2f}.")

else:
    st.title("About the model")
    st.markdown(f"""
**Primary model (Model B):** class-weighted LightGBM using {len(model.features)} features —
{", ".join(f"`{f}`" for f in model.features)}.
City population and age are excluded because in this synthetic dataset they can identify individual customers.

**Benchmark (Model A):** the same model with all ten features, kept for comparison.

**Training data:** Sparkov synthetic credit-card transactions. Train: 1 Jan 2019 – 20 Mar 2020,
validation: 21 Mar – 21 Jun 2020, test: 21 Jun – 31 Dec 2020 (chronological, no overlap).

#### Scores and thresholds
Two scales are used and kept apart:

| Scale | Meaning | Threshold (chosen on validation) |
|---|---|---|
| Raw model score | LightGBM output; inflated by class weighting, **not a probability** | F1-optimal alert threshold: **{model.raw_threshold:.3f}** |
| Calibrated probability | Isotonic calibration of the raw score; estimates the fraud probability | High tier ≥ **{model.tier_high:.3f}**, Medium tier ≥ **{model.tier_medium:.3f}** |

The High tier threshold is the F1-optimal threshold on the calibrated scale; the Medium threshold is the highest
calibrated probability that still captures 95 % of validation fraud.

#### Limitations
- The data is synthetic; performance on real bank data would be lower.
- The same validation period is used for early stopping, threshold selection and calibration.
- Explanations (SHAP) describe how the model reasons, not what causes fraud.
- A score is a risk indicator for an analyst, never proof of fraud.
""")
    st.subheader("Features")
    st.dataframe(pd.DataFrame({"meaning": FEATURES}).loc[model.features], width="stretch")
