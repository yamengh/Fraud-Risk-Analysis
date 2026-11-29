# 10 — Glossary

Plain-language explanations of the terms used in the project.

## Data

| Term | Meaning |
|---|---|
| **Labelled data** | Every transaction is marked as fraud (1) or legitimate (0), so a model can learn from examples. |
| **Synthetic data** | Data created by a computer program (here, the Sparkov generator). The people and transactions are not real. |
| **Class imbalance** | One class is much rarer than the other. Here fraud is 0.52 % of transactions. |
| **EDA** (exploratory data analysis) | Looking at the data with tables and charts before modelling, to understand it and find problems. |
| **Feature** | One input value the model uses, e.g. the amount or the hour. |
| **Feature engineering** | Creating new, more useful features from raw data, e.g. "amount ÷ the card's average". |
| **One-hot encoding** | Turning a category (e.g. `shopping_net`) into yes/no columns so a model can use it. |
| **Data leakage** | The model sees information during training that it could not have in real use (e.g. future data), so results look too good. |
| **Shortcut** | A pattern the model can exploit that is not the real behaviour, e.g. PaySim's "amount = full balance" artefact. |

## Evaluation

| Term | Meaning |
|---|---|
| **Train / validation / test** | Train = learn; validation = tune and choose; test = final, untouched check. |
| **Chronological split** | Train on older data, test on newer data — like real use. |
| **Threshold** | The score above which a transaction is flagged as fraud. |
| **TP / FP / FN / TN** | True positive = caught fraud · False positive = false alarm · False negative = missed fraud · True negative = correctly passed legitimate transaction. |
| **Confusion matrix** | The 2×2 table of TP, FP, FN and TN. |
| **Accuracy** | Share of all predictions that are correct. Misleading here: always saying "legitimate" gives 99.6 %. |
| **Precision** | Of all alerts, the share that are really fraud. "How many of my alarms are right?" |
| **Recall** | Of all fraud, the share that was caught. "How much fraud did I find?" |
| **F1-score** | One number balancing precision and recall. |
| **ROC-AUC** | How well the model ranks fraud above legitimate transactions (0.5 = random, 1 = perfect). Can look great even with many false alarms when fraud is rare. |
| **PR-AUC** (average precision) | Like ROC-AUC but focused on the rare class; the main metric of this project. A random model scores the fraud rate (~0.004). |
| **Baseline** | A simple model to compare against (here: dummy and logistic regression). |
| **Ablation** | Removing a part (here two features) and measuring how much the result changes. |
| **Standard deviation (±)** | How much a result varies between repetitions. |

## Models

| Term | Meaning |
|---|---|
| **Dummy classifier** | Always predicts the most common class ("legitimate"). A sanity check. |
| **Logistic regression** | A simple linear model; each feature pushes the risk up or down by a fixed amount. |
| **Decision tree** | A flowchart of yes/no questions ("amount > $200?") leading to a prediction. |
| **Random forest** | Many decision trees trained on random parts of the data; they vote. |
| **Gradient boosting** | Trees built one after another, each correcting the previous trees' mistakes. |
| **LightGBM** | A fast gradient-boosting library; the main model here. |
| **Class weights** | Making mistakes on rare fraud cases count more during training. |
| **Early stopping** | Stop adding trees when the validation result no longer improves (prevents overfitting). |
| **Overfitting** | The model memorises the training data instead of learning general patterns. |
| **Model A / Model B** | A = all 10 features (benchmark). B = without city population and age (primary). |
| **Pipeline** | The complete chain: preprocessing → model → calibration → tier. Saved as one file. |

## Risk scoring

| Term | Meaning |
|---|---|
| **Raw score** | The model's direct output (0–1). With class weights it is inflated and **not** a probability. |
| **Calibration** | Adjusting scores so that "0.8" really means about 80 % chance of fraud. |
| **Isotonic regression** | The calibration method used: a step-shaped, never-decreasing mapping from raw score to real fraud rate. |
| **Calibrated probability** | The estimated chance that a transaction is fraud. |
| **Brier score** | Average squared error of the probabilities; lower is better. |
| **Reliability curve** | Chart of predicted probability vs actual fraud rate; perfect calibration is the diagonal. |
| **Risk tier** | Low / Medium / High group based on the calibrated probability, so analysts know what to check first. |

## Explainability

| Term | Meaning |
|---|---|
| **XAI** (explainable AI) | Methods that make model decisions understandable to people. |
| **SHAP** | Gives each feature a share of a prediction, based on Shapley values from game theory. The shares add up to the prediction. |
| **Global explanation** | Which features matter most overall. |
| **Local explanation** | Why one specific transaction got its score. |
| **Waterfall chart** | Shows how each feature moves one prediction up (red) or down (blue) from the average. |
| **Log-odds** | The internal scale SHAP uses for these models; higher = more likely fraud. |
| **LIME** | Another explanation method (planned comparison for Thesis II). |

## Tools

| Term | Meaning |
|---|---|
| **Python** | The programming language of the whole project. |
| **Jupyter notebook** | A document mixing Python code, its results and text — used for the experiments. Not a language. |
| **pandas / NumPy** | Python libraries for tables and numbers. |
| **scikit-learn** | Python machine-learning library (baselines, calibration, metrics). |
| **Streamlit** | Python library for building web dashboards. |
| **pytest** | Python testing tool. |
| **Git / GitHub** | Version control / website hosting the code repository. |
| **Kaggle** | Website hosting public datasets. |
