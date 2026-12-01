# 01 — Project brief

## Thesis details

| | |
|---|---|
| **Title** | Intelligent Financial Fraud Detection and Explainable Risk Analysis System |
| **Student** | Yamen Malek Hammoud |
| **Programme** | BSc Computer Science, University of Nyíregyháza |
| **Institute** | Institute of Mathematics and Computer Sciences |
| **Supervisor** | Vegera József |
| **Repository** | https://github.com/yamengh/Fraud-Risk-Analysis |

## Goal

Build and evaluate a system that

1. **detects** potentially fraudulent credit-card transactions,
2. gives every transaction a **calibrated risk score** (an estimated probability of fraud) and a **risk tier** (Low / Medium / High),
3. **explains** each score — which factors increased or decreased the risk,
4. presents all of this to a fraud analyst in a **dashboard**.

The user is a **fraud analyst** at a financial institution. The system supports the analyst; it never decides on its own.
A score is a **risk indicator, not proof of fraud**.

## The problem in one paragraph

Fraud is extremely rare (about 1 in 200 transactions), so a model that never predicts fraud is still over 99 % "accurate".
Fraud behaviour changes over time, so a model must be tested on *later* transactions than it learned from. Model scores
are often not real probabilities, so they must be calibrated before they can be used as risk. And an analyst can only act
on an alert if they understand why it was raised. The project addresses all four issues.

## Research questions

| | Question | Answered in |
|---|---|---|
| RQ1 | Which machine-learning approach detects fraud best under a realistic, time-based evaluation? | [Results §1](05_RESULTS.md#1-model-comparison) |
| RQ2 | How can model outputs be turned into risk scores and tiers that are meaningful for an analyst? | [Results §4](05_RESULTS.md#4-calibration-and-risk-tiers) |
| RQ3 | Which factors drive the predictions — transaction behaviour or customer identity? | [Results §2–3](05_RESULTS.md#2-explanations-shap) |
| RQ4 | How well does the model generalise to cardholders it has never seen? | [Results §5](05_RESULTS.md#5-unseen-cardholders) |

## Scope

**In scope:** supervised detection of card-transaction fraud on a public labelled dataset, model comparison,
class-imbalance handling, calibrated risk scoring, SHAP explanations, a prototype dashboard.

**Out of scope:**

* a real bank, real customer accounts or real money transfers
* connection to live banking systems
* money laundering (a related but different problem)
* claiming that the model *proves* fraud
* an LLM chatbot/assistant — removed from the core scope by the supervisor (overlap with another student's thesis);
  confirmed later as optional only ([D-002](09_DECISIONS_LOG.md#d-002--llm-assistant-removed-from-the-core-scope))

## Supervisor requirements

**Progress reports** by e-mail roughly every 2–3 weeks: work done, completed items, problems and questions, next steps.

**Thesis I evaluation** (end of the teaching period) requires:

* a thesis draft (PDF or Word) with introduction, objectives, literature review, system requirements, design, completed implementation and testing,
* the practical work in a public GitHub repository with a README and run instructions,
* a short summary of what is completed and what remains for Thesis II.

## Supervisor feedback timeline

| When | Feedback | Action taken |
|---|---|---|
| Sep 2026 | Agreed to supervise; asked for a project description | Proposal sent (ML detector + LLM assistant) |
| Sep 2026 | Keep the scope focused; use a public dataset; explainable AI is an important angle | — |
| Sep 2026 | Another student has a similar ML + LLM project → focus on **risk scoring and explainable ML**; title finalised | LLM removed from core scope; title adopted |
| Oct 2026 | Prioritise dataset selection and methodology; PaySim or Sparkov preferred over IEEE-CIS; compare 2–3 datasets, run EDA, start with a baseline; send a short report with comparison, methodology and architecture diagram | Progress report of 21 Nov 2026 |
| Nov 2026 | Very pleased. Sparkov approved; chronological split appropriate, but discuss the shared validation set as a limitation; **use Model B as the primary model and Model A as a benchmark**; an unseen-cardholder experiment would be valuable; distinguish raw scores from calibrated probabilities; a Streamlit dashboard is sufficient; LLM stays optional. Next: dashboard + saved pipeline, thesis chapters, public GitHub repository | All implemented; Thesis I draft and repository sent 29 Nov 2026 |
| Dec 2026 | Work "more than sufficient in scope and technical depth for Thesis I". Minor corrections: research questions numbered 1–4; architecture diagram must show the dashboard as implemented; keep the unseen-cardholder conclusions cautious (not generalised beyond the dataset). Thesis II plan approved. Keep the repository public with README and reproduction instructions | All corrections made |

## Status

| Work item | Status |
|---|---|
| Problem definition, objectives, research questions | ✅ Completed |
| Literature review | ✅ Draft completed (to be extended) |
| Dataset comparison, selection, exploratory analysis | ✅ Completed |
| Requirements and design | ✅ Completed |
| Feature engineering and training pipeline | ✅ Completed |
| Model comparison, calibration, risk tiers, SHAP | ✅ Completed |
| Ablation (Model A vs B) and unseen-cardholder evaluation | ✅ Completed |
| Streamlit dashboard with the saved pipeline | ✅ Completed (prototype) |
| Unit and dashboard tests | ✅ Completed (17 unit tests) |
| Public GitHub repository with README | ✅ Completed |
| Thesis I draft | ✅ Sent 29 Nov 2026; corrected after supervisor review (Dec 2026) |

## Plan for Thesis II

* **Stronger validation:** a separate period for calibration and threshold selection; repeat the time-based evaluation over several time windows.
* **More behavioural features** (e.g. the card's usual categories and hours) to recover part of the accuracy lost by removing city population and age.
* **Evaluate the explanations:** stability for similar transactions; comparison with an alternative method (LIME).
* **Dashboard improvements**, e.g. uploading a file of new transactions.
* **Complete the thesis text:** results discussion, conclusion, final editing.
