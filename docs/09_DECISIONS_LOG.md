# 09 — Decisions log

Every important decision, why it was made, the alternatives, and the supervisor's position.

**Supervisor status:** ✅ Approved · 💡 Recommended by supervisor · 📝 Discussed in report · — Not applicable

---

### D-001 — Thesis title
* **Decision:** "Intelligent Financial Fraud Detection and Explainable Risk Analysis System"
* **Why:** describes the problem and the contribution instead of the development process ("Design and Implementation of…").
* **Alternatives:** "Design and Implementation of an AI-Based Financial Fraud Detection System"; "Explainable Financial Fraud Detection and Risk Scoring Using Machine Learning".
* **Supervisor:** ✅ Finalised (Sep 2026)

### D-002 — LLM assistant removed from the core scope
* **Decision:** no LLM chatbot as a core component; focus on risk scoring and explainable ML.
* **Why:** another student supervised by the same professor has a similar ML + LLM project.
* **Alternative:** the original idea (ML detector + LLM assistant explaining the results).
* **Supervisor:** 💡 Recommended (Sep 2026); confirmed in Nov 2026 that it is optional and stays outside the core scope.

### D-003 — Use a public labelled dataset
* **Decision:** public dataset with fraud labels; no real bank data or integration.
* **Why:** objective, measurable results; no privacy or access problems; feasible for a BSc project.
* **Supervisor:** 💡 Recommended

### D-004 — Sparkov selected as the dataset
* **Decision:** Sparkov synthetic credit-card transactions.
* **Why:** interpretable features, 9,651 fraud cases, realistic imbalance, manageable size, long card histories. See [Dataset comparison](02_DATASET_COMPARISON.md).
* **Alternatives:** PaySim — rejected (balance shortcut: amount = full balance in 97.8 % of fraud vs 0.00 % of legitimate); IEEE-CIS — rejected (many features with hidden meaning).
* **Supervisor:** ✅ Approved, provided the synthetic-data limitations are acknowledged.

### D-005 — Features use only past information; personal data and gender excluded
* **Decision:** features describe the transaction and the card's earlier behaviour; names, address, card number, merchant name, job, location identifiers and **gender** are not model inputs.
* **Why:** avoid data leakage; privacy; scores must not depend on a sensitive attribute.
* **Supervisor:** 📝 Reported

### D-006 — Chronological train / validation / test split
* **Decision:** keep the provided test file untouched; last 3 months of the train file = validation.
* **Why:** realistic evaluation — learn from the past, test on the future.
* **Alternative:** random split (rejected: future information in training, over-optimistic).
* **Supervisor:** ✅ Appropriate. The shared use of the validation set (early stopping, thresholds, calibration) must be discussed as a limitation → done.

### D-007 — Class weighting instead of resampling
* **Decision:** class weights during training only; validation and test keep the natural fraud rate.
* **Why:** keeps all real transactions; supported directly by the models; avoids synthetic examples.
* **Alternatives:** random undersampling, SMOTE.
* **Supervisor:** 📝 Reported

### D-008 — Model B is the primary model
* **Decision:** class-weighted LightGBM **without city population and age** (Model B) is the primary model; the full model (Model A) is kept as a benchmark.
* **Why:** these two attributes identify customers in this dataset and are demographic (age is sensitive). Model B relies on behaviour, gives more meaningful explanations and does not depend on generator-specific links between customer profile and fraud.
* **Cost:** about 0.05 lower PR-AUC (0.838 vs 0.893).
* **Supervisor:** 💡 Recommended — "the comparison itself is an important research contribution".

### D-009 — Evaluate on unseen cardholders
* **Decision:** hold out 20 % of cardholders completely; 5 repetitions.
* **Why:** 908 of 999 cards appear in both training and test, so the normal test mostly measures known customers.
* **Result:** no performance drop for either model on new customers — good evidence, within this synthetic dataset, that Model A's advantage is not simply memorisation of cardholders. Not generalised beyond the dataset (supervisor's caution).
* **Supervisor:** 💡 Suggested ("particularly valuable")

### D-010 — PR-AUC as the main metric; thresholds and calibration on validation
* **Decision:** select models by validation PR-AUC; F1-optimal alert threshold on validation; isotonic calibration on validation; report all metrics (precision, recall, F1, ROC-AUC, PR-AUC, confusion matrix) on test.
* **Why:** with rare fraud, accuracy and ROC-AUC look excellent even for poor models; the test set must never influence choices.
* **Supervisor:** ✅ Requested metrics included

### D-011 — Raw scores and calibrated probabilities are kept apart
* **Decision:** the alert threshold is on the raw score; risk tiers are on the calibrated probability; the dashboard shows both and labels the raw score as "not a probability".
* **Why:** class weighting inflates raw scores, so they cannot be read as probabilities.
* **Supervisor:** 💡 Requested

### D-012 — Three risk tiers
* **Decision:** High = F1-optimal calibrated threshold; Medium = threshold that captures 95 % of validation fraud; Low = rest.
* **Why:** analysts can review only a limited number of transactions; tiers set the priority (High + Medium = 1.1 % of transactions, 92.3 % of fraud).
* **Supervisor:** ✅ "should remain central to the thesis"

### D-013 — SHAP for explanations
* **Decision:** SHAP TreeExplainer, global and per transaction; plain-language reasons in the dashboard.
* **Why:** exact and fast for tree models; consistent, additive contributions.
* **Alternatives:** feature importance only; LIME (planned as a comparison in Thesis II).
* **Supervisor:** ✅ "should remain central to the thesis"

### D-014 — Python, LightGBM and Streamlit
* **Decision:** Python 3.12; LightGBM as the boosting library; Streamlit for the dashboard.
* **Why:** LightGBM is fast on 1.3 M training rows (XGBoost considered; one library keeps the experiment focused); Streamlit gives a web dashboard in pure Python.
* **Supervisor:** ✅ Streamlit "entirely sufficient"

### D-015 — Public GitHub repository; data and models not stored
* **Decision:** code, notebooks, results and figures on GitHub; data and trained models regenerated with documented commands.
* **Why:** reproducibility; the data belongs to Kaggle; large files do not belong in Git.
* **Supervisor:** 💡 Requested
