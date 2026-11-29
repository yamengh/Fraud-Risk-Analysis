# 03 — Data and features

## The Sparkov data

Each row is one card transaction. Original columns:

| Group | Columns |
|---|---|
| Transaction | `trans_date_trans_time`, `unix_time`, `amt` (amount), `category`, `merchant`, `trans_num` (ID) |
| Card / customer | `cc_num` (card number), `first`, `last`, `gender`, `street`, `city`, `state`, `zip`, `lat`, `long`, `city_pop`, `job`, `dob` |
| Merchant location | `merch_lat`, `merch_long` |
| Label | `is_fraud` (1 = fraud, 0 = legitimate) |

All people, cards and merchants are **simulated** — they do not exist.

## Exploratory findings

Notebook: [`01_eda.ipynb`](../notebooks/01_eda.ipynb). All numbers were computed from the downloaded files.

| Finding | Value | Meaning |
|---|---|---|
| Fraud share | 9,651 of 1,852,394 = **0.52 %** (train file 0.58 %, test file 0.39 %) | Extreme imbalance → accuracy is useless |
| Amount | median **$390** fraud vs **$47** legitimate; no fraud above ~**$1,376** | Fraud amounts are larger; the ceiling is probably a generator rule |
| Category | highest: shopping_net 1.59 %, misc_net 1.30 %, grocery_pos 1.27 %; lowest ~0.15 % (health_fitness, home) | Category matters; fraud also happens in shops, not only online |
| Time of day | ~**2.6 %** at 22:00–23:59, ~1.3 % at 00:00–03:59, ~**0.1 %** during the day | Very strong night pattern — suspiciously clean |
| Day of week | ~0.40 % (Monday) to ~0.64 % (Thursday/Friday) | Moderate effect |
| Age | 0.39 % (35–44) to 0.75 % (75+) | Different age groups have different fraud rates in this generator |
| Amount vs card's usual | median **5.3×** the card's previous average for fraud vs **0.66×** legitimate | Unusual spending *for that card* is a strong signal |
| Time since card's previous transaction | median **1.4 h** fraud vs **4.4 h** legitimate | Fraud comes in quick bursts |
| Customer–merchant distance | no difference | Merchant locations are random in the generator |

Figures: [`reports/figures/sparkov_*.png`](../reports/figures/)

## Model features

Ten features were engineered ([`src/features.py`](../src/features.py)). **Rule:** every feature may use only information
that exists at the moment the transaction happens — the transaction itself and the **same card's earlier** transactions.

| Feature | Meaning | Why it is useful | Model A | Model B |
|---|---|---|:-:|:-:|
| `amt` | Transaction amount (USD) | Fraud amounts are larger | ✅ | ✅ |
| `category` | Merchant category (14 values) | Fraud rates differ by category | ✅ | ✅ |
| `hour` | Hour of day | Strong night pattern | ✅ | ✅ |
| `day_of_week` | Day of week (0 = Monday) | Moderate weekday pattern | ✅ | ✅ |
| `distance_km` | Distance customer ↔ merchant | Common fraud signal in real data (no signal here) | ✅ | ✅ |
| `amt_vs_card_avg` | Amount ÷ average of the card's previous amounts | "Is this unusual *for this card*?" | ✅ | ✅ |
| `hours_since_prev` | Hours since the card's previous transaction | Fraud happens in quick bursts | ✅ | ✅ |
| `card_txn_24h` | Transactions on the card in the last 24 h (incl. this one) | Sudden activity | ✅ | ✅ |
| `age` | Card holder's age at transaction time | Fraud rate differs by age group | ✅ | ❌ |
| `city_pop` | Population of the card holder's city | Customer profile | ✅ | ❌ |

**Card-history features** (`amt_vs_card_avg`, `hours_since_prev`, `card_txn_24h`) describe *behaviour*. For a card's very
first transaction there is no history, so neutral values are used: ratio 1.0, a gap of 168 h (one week) and a count of 1.

**Model B** drops `age` and `city_pop` — see [Methodology §8](04_METHODOLOGY.md#8-ablation-model-a-vs-model-b) and
[D-008](09_DECISIONS_LOG.md#d-008--model-b-is-the-primary-model).

## Removed columns and why

| Column(s) | Reason |
|---|---|
| `first`, `last`, `street` | Personal data |
| `trans_num` | Transaction ID — no meaning |
| `cc_num` | Card number — used **only** to group a card's history, never as a model input |
| `merchant` | 693 simulated names with no meaning beyond the name |
| `job` | ~500 job titles; too many values, little meaning |
| `city`, `state`, `zip` | Location identifiers |
| `lat`, `long`, `merch_lat`, `merch_long` | Raw coordinates; summarised as `distance_km` |
| `dob` | Replaced by `age` |
| `gender` | **Sensitive attribute** — excluded on purpose so that scores never depend on gender |
| `trans_date_trans_time`, `unix_time` | Replaced by `hour`, `day_of_week` and the card-history features |

## Why "no future information" matters

If a feature used later transactions (for example the card's average over its *whole* history), the model would see
information it cannot have in real life, and the results would look better than they really are. This is called
**data leakage**. The unit tests check that changing a later transaction never changes earlier features
([Testing](08_TESTING.md)).
