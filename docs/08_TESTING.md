# 08 — Testing

## How to run

```bash
python -m pytest
```

Result: **17 passed**. The tests use small, hand-made examples where the correct answer is known, so they run without
the real dataset (about one minute).

## Feature tests — [`tests/test_features.py`](../tests/test_features.py)

| Test | What it checks |
|---|---|
| `test_first_transaction_of_a_card_has_neutral_history_features` | A card's first transaction gets ratio 1.0, a one-week gap and a 24-hour count of 1 |
| `test_amount_is_compared_with_the_average_of_previous_transactions_only` | `amt_vs_card_avg` divides by the average of **earlier** amounts only |
| `test_time_gap_and_24h_count` | Hours since previous transaction and the 24-hour count are correct, including the exact 24-hour boundary |
| `test_cards_do_not_share_history` | One card's history never affects another card |
| `test_changing_a_future_transaction_does_not_change_earlier_features` | **No future information:** changing a later transaction leaves all earlier features identical |
| `test_time_and_age_features` | Hour, weekday, age and distance are computed correctly |
| `test_new_transaction_features_match_batch_features` | The dashboard's single-transaction features equal the training features |
| `test_new_transaction_ignores_history_after_its_time` | The dashboard uses only transactions before the chosen time |

## Pipeline tests — [`tests/test_pipeline.py`](../tests/test_pipeline.py)

| Test | What it checks |
|---|---|
| `test_model_b_excludes_customer_identifying_features` | Model B does not use `city_pop` or `age` |
| `test_splits_are_chronological_and_test_file_is_untouched` | Correct train / validation / test boundaries |
| `test_best_f1_threshold_separates_perfectly_separable_scores` | Threshold selection finds the perfect threshold when one exists |
| `test_recall_threshold_reaches_target_recall` | The Medium-tier threshold really reaches 95 % recall |
| `test_evaluate_confusion_counts_add_up` | TP / FP / FN / TN and precision / recall are computed correctly |
| `test_tier_table_totals` | Tier table counts and fraud rates add up |
| `test_pipeline_learns_a_simple_pattern` | End-to-end: the real training pipeline learns an injected fraud rule (PR-AUC > 0.8) |
| `test_calibrated_scores_are_probabilities_and_tiers_are_ordered` | Probabilities lie between 0 and 1; a higher probability never gets a lower tier |
| `test_model_uses_only_its_own_features` | Extra columns in the input do not change the score |

## Dashboard tests

All four pages were run automatically with Streamlit's testing framework (`streamlit.testing.v1.AppTest`):
no page raised an error, and the displayed numbers matched the result files (e.g. PR-AUC 0.838, precision 81.4 %,
recall 73.2 % for Model B). The pages were also checked manually in the browser.

## Result verification

* Re-running the experiments with fixed seeds gives **identical** numbers (the ablation notebook reproduces notebook 02 exactly; `src.train` reproduces both).
* All reported totals were cross-checked: split sizes add up to 1,852,394 rows and 9,651 fraud cases; every confusion matrix adds up to 555,719 test transactions; precision, recall and F1 were recomputed from the counts.
* Exact split timestamps were verified: no overlap between training, validation and test.
