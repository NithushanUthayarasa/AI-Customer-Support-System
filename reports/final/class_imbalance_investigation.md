# Controlled Class-Imbalance Investigation: Intent, Sentiment, and Priority

**Project:** Neirah AI Customer Support System  
**Date:** 2026-12-07  
**Scope:** Controlled, read-only investigation of `class_weight="balanced"` across Intent, Sentiment, and Priority using the frozen `data/ml/{train,validation,test}.csv` splits (`random_state=42`). No production `.joblib` models, datasets, Decision Engine rules, RAG, or API behavior were modified.

---

## 1. Objective

Determine whether `class_weight="balanced"` improves minority-class recall, Macro F1, and practical behavior for Intent, Sentiment, and Priority, comparing both fixed-config (`class_weight` toggled on the selected model) and best-balanced configurations selected on **validation** Macro F1 (`TRAIN -> fitting`, `VALIDATION -> selection`, `TEST -> final held-out comparison`).

---

## 2. Dataset Distributions (Verified Unchanged)

Frozen `data/ml/test.csv` SHA-256 (verified before & after): `cf88f8e25d55d15f68e6d901481057c6295f10f6dc0bb1c600f43fcb58fd9aba`.

### Intent (`n = 4,000`: `2,799` Train / `601` Val / `600` Test)
- **Overall:** `Technical: 2,470 (61.75%)`, `Billing: 493 (12.33%)`, `Service: 444 (11.10%)`, `Account: 369 (9.23%)`, `General: 224 (5.60%)`
- **Majority / Minority Ratio:** `2,470 / 224 = 11.03 : 1` (`Technical` vs `General`)
- **Train:** `Technical 1729`, `Billing 345`, `Service 310`, `Account 259`, `General 156`
- **Val:** `Technical 371`, `Billing 74`, `Service 67`, `Account 55`, `General 34`
- **Test:** `Technical 370`, `Billing 74`, `Service 67`, `Account 55`, `General 34`

### Sentiment (`n = 4,000`)
- **Overall:** `Neutral: 2,303 (57.58%)`, `Negative: 1,618 (40.45%)`, `Positive: 79 (1.98%)`
- **Majority / Minority Ratio:** `2,303 / 79 = 29.15 : 1` (`Neutral` vs `Positive`)
- **Train:** `Neutral 1613`, `Negative 1133`, `Positive 53`
- **Val:** `Neutral 345`, `Negative 243`, `Positive 13`
- **Test:** `Neutral 345`, `Negative 242`, `Positive 13`

### Priority (`n = 4,000`, supporting-only)
- **Overall:** `Medium: 1,035 (25.88%)`, `High: 1,001 (25.03%)`, `Low: 986 (24.65%)`, `Critical: 978 (24.45%)`
- **Majority / Minority Ratio:** `1,035 / 978 = 1.06 : 1` (near-balanced)
- **Train:** `Medium 716`, `High 710`, `Low 689`, `Critical 684`
- **Val:** `High 157`, `Medium 152`, `Low 147`, `Critical 145`
- **Test:** `Medium 167`, `Low 150`, `Critical 149`, `High 134`

---

## 3. Current Official Model Configurations

| Task | Status | Experiment | Model & Vectorizer | `class_weight` | Val Macro F1 | Test Macro F1 |
|---|---|---|---|---|---:|---:|
| Intent | `CURRENT OFFICIAL BASELINE` | `EXP_05` | `LogisticRegression` (`C=4.0`), Word TF-IDF `(1,2)` | `None` | `0.9948` | `0.9955` |
| Sentiment | `CURRENT OFFICIAL BASELINE` | `EXP_40` | `LinearSVC` (`C=4.0`), Char TF-IDF `(3,5)` | `balanced` | `0.7774` | `0.8097` |
| Priority | `CURRENT OFFICIAL BASELINE` (supporting-only) | `EXP_08` | `LogisticRegression` (`C=1.0`), Word TF-IDF `(1,2)` | `balanced` | `0.2846` | `0.2686` |

---

## 4. Fixed-Config & Best-Balanced Comparison

### Validation & Held-Out Test Summary

| Task | Configuration | Role | Val Acc | Val Macro F1 | Test Acc | Test Macro Prec | Test Macro Rec | Test Macro F1 | Test Weighted F1 | Train (s) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Intent | `EXP_05` (`LR, C=4, None`) | `CURRENT OFFICIAL BASELINE` | `0.9950` | `0.9948` | `0.9967` | `0.9944` | `0.9968` | `0.9955` | `0.9967` | `0.3468` |
| Intent | `EXP_10` (`LR, C=4, balanced`) | `EXPERIMENTAL BALANCED MODEL` (Fixed-Config) | `0.9900` | `0.9880` | `0.9917` | `0.9845` | `0.9951` | `0.9897` | `0.9917` | `0.2635` |
| Intent | `EXP_20` (`LinearSVC, C=4, balanced`) | `EXPERIMENTAL BALANCED MODEL` (Best-Balanced) | `0.9933` | `0.9931` | `0.9950` | `0.9915` | `0.9962` | `0.9938` | `0.9950` | `0.1424` |
| Sentiment | `EXP_40` (`LinearSVC, char, C=4, balanced`) | `CURRENT OFFICIAL BASELINE` (= Best-Balanced) | `0.9700` | `0.7774` | `0.9717` | `0.9823` | `0.7594` | `0.8097` | `0.9679` | `0.3723` |
| Sentiment | `EXP_35` (`LinearSVC, char, C=4, None`) | `EXPERIMENTAL UNBALANCED` (Fixed-Config) | `0.9684` | `0.7762` | `0.9683` | `0.9805` | `0.7082` | `0.7408` | `0.9619` | `0.3379` |
| Priority | `EXP_08` (`LR, C=1, balanced`) | `CURRENT OFFICIAL BASELINE` (= Best-Balanced) | `0.2845` | `0.2846` | `0.2717` | `0.2697` | `0.2707` | `0.2686` | `0.2698` | `0.1349` |
| Priority | `EXP_03` (`LR, C=1, None`) | `EXPERIMENTAL UNBALANCED` (Fixed-Config) | `0.2679` | `0.2666` | `0.2733` | `0.2710` | `0.2714` | `0.2697` | `0.2714` | `0.2315` |

---

## 5. Per-Class Held-Out Test Comparison & Minority-Class Analysis

### Intent (Test `n = 600`)
- **`EXP_05` (`CURRENT OFFICIAL BASELINE`, `None`):** `Billing` (P=`0.9865`, R=`0.9865`, F1=`0.9865`), `Technical` (P=`1.0000`, R=`0.9973`, F1=`0.9986`), `Account` (P=`1.0000`, R=`1.0000`, F1=`1.0000`), `Service` (P=`0.9853`, R=`1.0000`, F1=`0.9926`), `General` (P=`1.0000`, R=`1.0000`, F1=`1.0000`).
- **`EXP_10` (`EXPERIMENTAL BALANCED`, `balanced`):** `Account` precision drops (`1.0000 -> 0.9649`, F1 `1.0000 -> 0.9821`), `Service` precision drops (`0.9853 -> 0.9710`, F1 `0.9926 -> 0.9853`), `Technical` recall drops (`0.9973 -> 0.9892`), while `Account`/`Service`/`General` recall remain `1.0000` (already saturated).
- **`EXP_20` (Best-Balanced `LinearSVC`):** `Technical` recall `0.9946`, `Service` F1 `0.9853`, `Macro F1 = 0.9938` (still below `EXP_05`'s `0.9955`).
- **Confusion Matrices (Test, order `Billing, Technical, Account, Service, General`):**
  - `EXP_05`: `[[73, 0, 0, 1, 0], [1, 369, 0, 0, 0], [0, 0, 55, 0, 0], [0, 0, 0, 67, 0], [0, 0, 0, 0, 34]]`
  - `EXP_10`: `[[73, 0, 0, 1, 0], [1, 366, 2, 1, 0], [0, 0, 55, 0, 0], [0, 0, 0, 67, 0], [0, 0, 0, 0, 34]]`
  - `EXP_20`: `[[73, 0, 0, 1, 0], [1, 368, 0, 1, 0], [0, 0, 55, 0, 0], [0, 0, 0, 67, 0], [0, 0, 0, 0, 34]]`

### Sentiment (Test `n = 600`)
- **`EXP_40` (`CURRENT OFFICIAL BASELINE`, `balanced`):** `Positive` (P=`1.0000`, **R=`0.3077`**, **F1=`0.4706`**, `support=13`), `Neutral` (P=`0.9634`, R=`0.9913`, F1=`0.9771`), `Negative` (P=`0.9834`, R=`0.9793`, F1=`0.9814`).
- **`EXP_35` (`EXPERIMENTAL UNBALANCED`, `None`):** `Positive` recall **halves** to **`0.1538`** (`2/13`, **F1=`0.2667`**), dropping Test Macro F1 from `0.8097` to `0.7408` (`-0.0689`), with zero improvement to `Neutral` or `Negative`.
- **Confusion Matrices (Test, order `Positive, Neutral, Negative`):**
  - `EXP_40`: `[[4, 8, 1], [0, 342, 3], [0, 5, 237]]`
  - `EXP_35`: `[[2, 10, 1], [0, 342, 3], [0, 5, 237]]`

### Priority (Test `n = 600`, supporting-only)
- **`EXP_08` (`CURRENT OFFICIAL BASELINE`, `balanced`):** `Low` F1=`0.3176`, `Medium` F1=`0.2658`, `High` F1=`0.2205`, `Critical` F1=`0.2705` (`Macro F1=0.2686`).
- **`EXP_03` (`EXPERIMENTAL UNBALANCED`, `None`):** `Low` F1=`0.3171`, `Medium` F1=`0.2882`, `High` F1=`0.2264`, `Critical` F1=`0.2472` (`Macro F1=0.2697`).
- **Confusion Matrices (Test, order `Low, Medium, High, Critical`):**
  - `EXP_08`: `[[54, 35, 30, 31], [56, 42, 34, 35], [40, 37, 29, 28], [40, 35, 36, 38]]`
  - `EXP_03`: `[[52, 42, 29, 27], [50, 49, 35, 33], [38, 41, 30, 25], [38, 41, 37, 33]]`

---

## 6. Answers to Investigation Questions & Conclusions

1. **Intent — `BASELINE_BETTER`:**
   - The `61.75%` `Technical` majority class is a real concern for *out-of-distribution* natural-language phrasing (e.g., `"What are your customer support hours?"`), because weak-supervision templates dominate in-distribution accuracy. However, on the held-out test set, `Account`, `Service`, and `General` already achieve `1.0000` recall under `EXP_05` (`class_weight=None`). Enabling `class_weight="balanced"` (`EXP_10`, `EXP_20`) **does not improve minority recall**, slightly hurts `Account`/`Service` precision and `Technical` recall, and lowers Macro F1 (`0.9955 -> 0.9897` / `0.9938`). **Recommendation:** Keep `EXP_05` unchanged.
2. **Sentiment — `BALANCED_BETTER`:**
   - The `29.15:1` imbalance (`79/4,000` `Positive`) is severe. The existing `class_weight="balanced"` (`EXP_40`) **doubles** `Positive` test recall (`0.1538 -> 0.3077`) and raises Test Macro F1 by `+0.0689` (`0.7408 -> 0.8097`) without hurting `Neutral` or `Negative`. **Recommendation:** Keep `EXP_40` (`class_weight="balanced"`).
3. **Priority — `NO_MEANINGFUL_DIFFERENCE`:**
   - Given the `1.06:1` class ratio, balancing is not materially needed and changes Test Macro F1 by only `0.0011` (`0.2686` vs `0.2697`, both near random 4-class `0.25`). **Recommendation:** Keep `EXP_08` strictly as `supporting_only=True`.

*(No statistical significance test was fabricated; differences on small minority counts like `Positive n=13` are descriptive only.)*

---

## 7. Limitations & Confirmation of Immutability

- **Limitations:** Weak-supervision labels (Intent/Sentiment), small `Positive` test support (`n=13`), and weak lexical signal in `Ticket Priority` cannot be fundamentally solved by `class_weight` alone.
- **Immutability Confirmed:** Frozen `.joblib` artifacts, `data/ml/test.csv` (SHA-256 `cf88f8e25d55d15f68e6d901481057c6295f10f6dc0bb1c600f43fcb58fd9aba`), official metrics, Decision Engine, RAG, API, and dashboard were not modified.
