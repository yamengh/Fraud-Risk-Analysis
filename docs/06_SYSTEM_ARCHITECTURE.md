# 06 — System architecture

![Architecture](../reports/figures/architecture.png)

The system has two parts:

1. **Model-development pipeline** (offline) — loads the data, builds features, trains and evaluates models, calibrates
   scores, sets the risk tiers and **saves the complete pipeline**.
2. **Dashboard** (interactive) — loads the saved pipeline and uses the **same feature code** to score and explain transactions.

Because both parts share the same modules, a transaction is scored in the dashboard exactly as during training.

## Data flow

```mermaid
flowchart TD
    A[Kaggle CSV files<br/>fraudTrain.csv, fraudTest.csv] --> B[src/features.py<br/>load + build features]
    B --> C[src/pipeline.py<br/>chronological split]
    C --> D[train LightGBM<br/>early stopping on validation]
    D --> E[thresholds + isotonic calibration<br/>chosen on validation]
    E --> F[(models/model_b.joblib<br/>models/model_a.joblib)]
    E --> G[(reports/final_models.csv<br/>final_risk_tiers.csv)]
    E --> H[(data/processed/<br/>dashboard_test.parquet<br/>card_history.parquet)]
    F --> I[app/dashboard.py]
    H --> I
    I --> J[Analyst: score, tier, SHAP explanation]
```

## Components

| File | Responsibility |
|---|---|
| [`src/features.py`](../src/features.py) | `load_sparkov` reads both CSV files; `build_features` creates all features using only each card's earlier transactions; `features_for_new_transaction` does the same for one new transaction (used by the dashboard) |
| [`src/pipeline.py`](../src/pipeline.py) | Chronological split, preprocessing (one-hot category), LightGBM training, threshold selection, isotonic calibration, risk tiers, metrics. The **`FraudModel`** class bundles preprocessor + model + calibrator + thresholds and offers `raw_score`, `calibrated_score` and `tier` |
| [`src/train.py`](../src/train.py) | Trains Model B and Model A (~2 min), saves them, writes the result tables and the dashboard data |
| [`app/dashboard.py`](../app/dashboard.py) | Streamlit web dashboard (4 pages) |
| [`src/architecture_diagram.py`](../src/architecture_diagram.py) | Draws the architecture figure |
| [`notebooks/`](../notebooks/) | 01 exploration · 02 model comparison, calibration, SHAP · 03 ablation · 04 unseen cardholders |
| [`tests/`](../tests/) | 17 unit tests |

## Generated files

| File | Created by | Content | In Git? |
|---|---|---|---|
| `models/model_b.joblib`, `model_a.joblib` | `src.train` | Saved `FraudModel` pipelines | No (regenerated) |
| `data/processed/dashboard_test.parquet` | `src.train` | Test transactions with raw score, probability, tier; card numbers replaced by aliases ("Card 0416") | No |
| `data/processed/card_history.parquet` | `src.train` | Every card's transaction history (for "Assess a new transaction") | No |
| `reports/*.csv`, `*.json` | notebooks, `src.train` | All result tables | Yes |
| `reports/figures/*.png` | notebooks, scripts | All figures | Yes |

The raw data (`data/raw/`) is downloaded from Kaggle and is not stored in the repository.

## Technologies

| Technology | Used for | Why |
|---|---|---|
| Python 3.12 | everything | standard for data science |
| pandas, NumPy | data handling, feature engineering | fast, vectorised processing of 1.85 M rows |
| scikit-learn | preprocessing, baselines, isotonic calibration, metrics | consistent, well-tested library |
| LightGBM | main model | fast and accurate on large tabular data; class weights; early stopping |
| SHAP | explanations | exact, fast explanations for tree models (TreeSHAP) |
| Streamlit | dashboard | web app in pure Python; recommended by the supervisor |
| Jupyter | experiments | code, results and explanations in one document |
| pytest | testing | simple, standard Python testing |
| Git / GitHub | version control, publication | reproducible public repository |

## Design principles

* **No future information** anywhere (features, thresholds, calibration).
* **One source of truth** for scoring (`FraudModel`) — training, experiments and dashboard cannot drift apart.
* **Privacy:** no names, addresses, card numbers or gender in the model; aliases in the dashboard.
* **Reproducibility:** fixed seeds, pinned library versions ([`requirements.txt`](../requirements.txt)), documented commands.
