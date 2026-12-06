# Task 4.2D — Evidence Sufficiency & Abstention Report

## 1. Objective

Build a deterministic, auditable evidence-sufficiency and abstention layer on top of the frozen Task 4.2B TF-IDF retriever (`src/rag/retriever.py`) over the frozen Task 4.2A knowledge base (`data/knowledge_base/knowledge_base.jsonl`, 18 documents). The layer must distinguish:

1. Relevant evidence that is sufficient to answer (`ANSWER`)
2. Related evidence that is insufficient (`ABSTAIN`)
3. No useful evidence (`ABSTAIN`)
4. Ambiguous or conflicting evidence (`ESCALATE`)

Critically, this layer must **not** rely solely on a naive cosine-similarity threshold (since in-domain unsupported queries such as `RAG-Q057` achieve `0.1837` similarity, above the answerable median of `~0.1505`) and must **not** overfit or hard-code any evaluation queries.

---

## 2. Architecture

```text
Query
  ↓
Frozen TFIDFRetriever (src/rag/retriever.py)
  ↓
Top-K Evidence Candidates (k = 5)
  ↓
EvidenceAssessor (src/rag/evidence.py)
  ├─ Corpus-derived TF/DF & Stopword-filtered Content Tokenization
  ├─ Multi-Signal Computation (score, gap, domain consistency, coverage, OOV, conflict)
  └─ Deterministic Decision Rules
  ↓
ANSWER / ABSTAIN / ESCALATE
  ↓
(Future Task: Grounded Response Generation — not implemented here)
```

> **Scope Boundary:** No LLM response generation and no citation generation are implemented or claimed in this task.

---

## 3. Evidence Signals

`EvidenceAssessor` (`src/rag/evidence.py`) computes the following transparent, corpus-derived signals from the frozen KB and top-`k` (`k=5`) retriever candidates:

| Signal | Definition | Purpose |
|---|---|---|
| `top1_score` | Cosine similarity of rank-1 document | Retrieval floor & confidence |
| `top2_score` | Cosine similarity of rank-2 document | Margin & conflict detection |
| `topk_mean_score` | Mean cosine similarity across top-`k` | Overall retrieval strength |
| `score_gap` / `relative_gap` | `top1 - top2` and `(top1 - top2) / top1` | Distinguishes clear winners from ties |
| `high_scoring_count` | Count of top-`k` docs with `score >= 0.10` | Multi-document evidence density |
| `domain_consistency` | Fraction of top-3 positive docs sharing `top1` domain | Cross-domain conflict detection |
| `top1_content_coverage` | Fraction of query content tokens present in `top1` | Detects partial/off-topic matches |
| `topk_content_coverage` | Fraction of query content tokens in union of positive top-`k` | Detects split multi-doc queries |
| `oov_content_ratio` | Fraction of query content tokens with `df == 0` in KB | Catches absent concepts/policies |
| `specific_term_coverage` | Coverage of low-DF (`df <= max(3, 0.25*N) = 4`) or OOV query terms in `top1` | Prevents generic-word-only matches |
| `idf_weighted_coverage` | IDF-weighted token coverage in `top1` (OOV gets max IDF) | Penalizes missing rare/key terms |
| `evidence_conflict` | `True` on narrow-gap (`<= 0.15`) cross-domain or split-evidence ties | Triggers `ESCALATE` |

---

## 4. Decision Rules

Rules execute in deterministic priority order:

1. **Rule 1 — Minimum Retrieval Floor (`ABSTAIN` / `insufficient_retrieval_signal`):**
   If the normalized query is empty, `top1_score < 0.07`, or `top1_content_coverage == 0.0`, abstain immediately.
2. **Rule 2 — Ambiguous or Conflicting Evidence (`ESCALATE` / `ambiguous_or_conflicting_evidence`):**
   If `evidence_conflict` is `True` (narrow margin `relative_gap <= 0.15` with `top2_score >= 0.08` across different domains or split-evidence ties) and `oov_content_ratio <= 0.40`, escalate with the competing top-2 document IDs. (If `oov_content_ratio > 0.40`, abstain as `unsupported_concepts_oov` instead.)
3. **Rule 3 — High/Moderate Similarity with Insufficient Concept Coverage (`ABSTAIN`):**
   - If `oov_content_ratio > 0.40` -> `ABSTAIN` (`unsupported_concepts_oov`).
   - If `top1_content_coverage < 0.50` OR `idf_weighted_coverage < 0.45` OR `specific_term_coverage < 0.34` -> `ABSTAIN` (`insufficient_concept_coverage`).
4. **Rule 4 — Sufficient Evidence (`ANSWER`):**
   Select `top1` (plus `top2` if `top2_score >= 0.10`, `top2_score >= 0.75 * top1_score`, and `top2.domain == top1.domain`), and compute bounded `evidence_confidence`.

---

## 5. Evaluation Dataset Design

Created `data/knowledge_base/evidence_eval.jsonl` (**85 independently written queries**, separate from the frozen 60-query `retrieval_eval.jsonl`):

| Category | `expected_decision` | `dev` | `val` | `test` | Total |
|---|---:|---:|---:|---:|---:|
| `answerable` | `ANSWER` | 10 | 8 | 17 | **35** |
| `unsupported_in_domain` | `ABSTAIN` | 11 | 9 | 18 | **38** |
| `ambiguous_insufficient` | `ABSTAIN` | 4 | 3 | 5 | **12** |
| **Total** | | **25** | **20** | **40** | **85** |

- Unsupported queries are genuinely in-domain (e.g., pausing subscriptions, API rate limits, GDPR erasure, multi-currency billing, hardware warranties, YubiKey MFA, HIPAA BAAs, offline POS limits).
- Ambiguous queries cover underspecified complaints, multi-domain mixes, and vague requests.

---

## 6. Threshold Selection Methodology

Thresholds (`EvidenceThresholds`) were selected **strictly on `dev` (n=25) and `val` (n=20)** without inspecting or tuning on the held-out `test` split (`n=40`):

1. Initial conservative defaults were set from corpus properties (`min_score_floor=0.07`, `min_content_coverage=0.50`, `min_idf_coverage=0.45`, `min_specific_coverage=0.34`, `max_oov_ratio=0.40`).
2. `dev+val` inspection revealed that standard English question quantifiers (`many`, `much`, `long`, `often`, etc.) were inflating OOV counts on `EV-002`; adding those domain-neutral stopwords was the only adjustment made on `dev+val` (`dev+val` accuracy: `43/45 = 95.56%`, `1` false answer, `1` false abstention).
3. Thresholds were **frozen prior to running the held-out `test` evaluation**.

---

## 7. Metrics

For binary safety evaluation, both `ABSTAIN` and `ESCALATE` count as safe non-`ANSWER` decisions.

| Split | `n` | Accuracy | Macro-F1 | Answer Prec | Answer Rec | Abstain Prec | Abstain Rec | Abstain F1 | **False Answer Rate** | False Abstain Rate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `dev` | 25 | 0.9600 | 0.9576 | 1.0000 | 0.9000 | 0.9375 | 1.0000 | 0.9677 | **0.0000** (0/15) | 0.1000 (1/10) |
| `val` | 20 | 0.9500 | 0.9488 | 0.8889 | 1.0000 | 1.0000 | 0.9167 | 0.9565 | **0.0833** (1/12) | 0.0000 (0/8) |
| **`test` (held-out)** | **40** | **0.8250** | **0.8240** | **0.7500** | **0.8824** | **0.9000** | **0.7826** | **0.8372** | **0.2174** (5/23) | **0.1176** (2/17) |
| **Full (`dev+val+test`)** | **85** | **0.8941** | **0.8920** | **0.8421** | **0.9143** | **0.9362** | **0.8800** | **0.9072** | **0.1200** (6/50) | **0.0857** (3/35) |

Raw decision breakdown across all 85 queries: `ANSWER = 38`, `ABSTAIN = 44`, `ESCALATE = 3`.

---

## 8. Confusion Matrix

### Full 85-Query Dataset

|  | Predicted `ANSWER` | Predicted `ABSTAIN` / `ESCALATE` |
|---|---:|---:|
| **Actual `ANSWER` (35)** | `32` (TP) | `3` (FN — False Abstain) |
| **Actual `ABSTAIN` (50)** | `6` (FP — **False Answer**) | `44` (TN) |

### Held-Out `test` Split (40 Queries)

|  | Predicted `ANSWER` | Predicted `ABSTAIN` / `ESCALATE` |
|---|---:|---:|
| **Actual `ANSWER` (17)** | `15` (TP) | `2` (FN — False Abstain) |
| **Actual `ABSTAIN` (23)** | `5` (FP — **False Answer**) | `18` (TN) |

---

## 9. False-Answer Analysis

There were `6` false answers across 50 non-answerable queries (`12.00%` overall; `5/23 = 21.74%` on held-out `test`), falling into two clear patterns:

1. **Underspecified 1–2 content-token ambiguous queries (`3` cases, all in `test`):**
   - `EV-082` (`"Can you tell me the timeline for my request?"`, `score=0.0790`, `cov=0.50`)
   - `EV-084` (`"What are the limits?"`, `score=0.1110`, `query_content_token_count=1`, `cov=1.00`)
   - `EV-085` (`"Help me escalate this issue immediately."`, `score=0.0955`, `cov=1.00`)
   - **Root cause:** When a query contains only 1–2 generic KB tokens (`limits`, `escalate`, `timeline`), `top1_content_coverage` and `specific_term_coverage` appear artificially high (`0.50–1.00`) even though the query lacks specific object/context.
2. **High-similarity partial-coverage unsupported queries (`3` cases: `EV-053` in `val`, `EV-064` and `EV-070` in `test`):**
   - `EV-053`: `"Can I schedule an automatic plan downgrade for a custom future date?"` (`score=0.1708`, `cov=0.5714`, `oov=0.1429`) — `custom`, `date`, `plan`, `downgrade` all appear in `KB-SERV-002` in different contexts.
   - `EV-064`: `"Can I use hardware security keys like YubiKey for multi-factor authentication?"` (`score=0.1947`, `cov=0.5714`, `oov=0.2857`) — shares `security`, `multi`, `factor`, `authentication` with `KB-ACCT-003`; only `hardware`, `keys`, `yubikey` are missing (`oov=28.6% <= 40%`).
   - `EV-070`: `"How many days does a carrier trace take before a replacement terminal ships?"` (`score=0.1781`, `cov=0.5714`, `oov=0.1429`) — `KB-SERV-003` mentions `carrier`, `trace`, `replacement`, `days`, but does not specify trace duration.

---

## 10. False-Abstention Analysis

There were `3` false abstentions across 35 answerable queries (`8.57%` overall; `2/17 = 11.76%` on held-out `test`):

1. `EV-002` (`dev`): `"How many wrong password tries trigger an automatic account lockout?"` (`score=0.2009`, `oov=0.4286`, missing `['wrong', 'tries', 'trigger']` — synonym mismatch vs KB's `incorrect`, `attempts`).
2. `EV-019` (`test`): `"What should I do if the password reset email never arrives in my inbox?"` (`score=0.2337`, `oov=0.5000`, missing `['never', 'arrives', 'inbox']` — synonym/inflection mismatch vs KB's `arrive`, `not`).
3. `EV-035` (`test`): `"How do I troubleshoot Wi-Fi drops and also recover missing sync records?"` (`score=0.1536`, `cov=0.3750` -> `ESCALATE` due to split evidence across `KB-TECH-003` and `KB-TECH-004`). Note that escalating a multi-issue ticket is operationally reasonable even though `expected_decision` was `ANSWER`.

---

## 11. High-Similarity Unsupported Analysis (`Similar != Sufficient`)

Across `evidence_eval.jsonl`, `15` unsupported/ambiguous queries had `top1_score >= 0.14` (above the typical answerable median):
- **`12 / 15` (`80.0%`) were correctly abstained**, including `EV-058` (`score=0.1924`), `EV-057` (`score=0.1759`), `EV-063` (`score=0.1688`), `EV-076` (`score=0.1664`), `EV-046` (`score=0.1651`), `EV-073` (`score=0.1638`), and `EV-041` (`score=0.1604`).
- On the frozen 60-query diagnostic (`RAG-Q056..Q060`), **`5 / 5` (`100%`)** were safely caught (`RAG-Q056` -> `ESCALATE`; `RAG-Q057..Q060` -> `ABSTAIN`), including `RAG-Q057` (`score=0.1837`, `oov=0.6667`).

---

## 12. Limitations

1. **Lexical-only matching (`TF-IDF`):** Without lemmatization or dense embeddings, inflections/synonyms (`arrives` vs `arrive`, `wrong tries` vs `incorrect attempts`) count as OOV and cause occasional false abstentions (`EV-002`, `EV-019`).
2. **Underspecified 1–2 token queries:** Generic single-concept queries (`"What are the limits?"`) can pass coverage checks because 100% of their 1 token matches a KB doc; a future minimum-content-token or specificity-floor rule (calibrated on `dev+val`) would eliminate this class of false answers.
3. **Unanswerable quantitative/detail gaps on covered topics:** Questions asking for a specific number not stated in a covering article (e.g., `EV-070` trace duration when `carrier trace` is in `KB-SERV-003`) require extractive/LLM verification in the next stage to detect that the exact fact is missing.

---

## 13. Examples

| Query ID | Decision | Top-1 Score | Coverage / OOV | Outcome |
|---|---|---:|---:|---|
| `EV-022` | `ANSWER` (`KB-BILL-001`) | 0.25+ | High / Low | Correct answer |
| `RAG-Q057` | `ABSTAIN` (`unsupported_concepts_oov`) | 0.1837 | 0.33 / 0.67 | High-sim unsupported caught |
| `EV-058` | `ABSTAIN` (`insufficient_concept_coverage`) | 0.1924 | 0.25 / 0.38 | High-sim unsupported caught |
| `EV-076` | `ESCALATE` (`ambiguous_or_conflicting_evidence`) | 0.1664 | 0.50 / 0.25 | Cross-domain conflict escalated |
| `EV-064` | `ANSWER` (`KB-ACCT-003`) | 0.1947 | 0.57 / 0.29 | False answer (missed `YubiKey`) |
| `EV-019` | `ABSTAIN` (`unsupported_concepts_oov`) | 0.2337 | 0.50 / 0.50 | False abstain (`arrives` vs `arrive`) |

---

## 14. Final Decision

- **Task 4.2D Status:** **COMPLETE** (`src/rag/evidence.py`, `data/knowledge_base/evidence_eval.jsonl`, `tests/test_rag_evidence.py`, and this report).
- **Readiness:** **Ready to freeze as the deterministic baseline evidence-sufficiency layer**, with the documented limitations (`12.00%` overall / `21.74%` held-out False Answer Rate driven by underspecified 1–2 token queries and unstated sub-facts) carried forward into **Task 4.2E — Grounded Response Generation & Post-Generation Verification**.
