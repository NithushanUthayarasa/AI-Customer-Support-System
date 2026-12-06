# Final RAG System Evaluation and Technical Report (Tasks 4.2A–4.2H)

## A. Executive Summary

This report consolidates the design, implementation, quantitative evaluation, and production decisions for the Retrieval-Augmented Generation (RAG) subsystem of the AI-Powered Customer Support Intelligence & Ticket Resolution System (`src/rag/`).

- **Purpose:** Ground customer-support responses strictly in an audited internal support knowledge base (`data/knowledge_base/knowledge_base.jsonl`), attach verifiable citations (`document_id`, `document_title`, `source`), and **abstain or escalate** rather than fabricate answers when evidence is missing, insufficient, or conflicting.
- **Role in Platform:** Sits downstream of ticket intake/triage (frozen ML intent/sentiment/priority models and Decision Engine) to provide deterministic, citation-backed resolution guidance without requiring any external LLM API or API key.
- **Final Production Retrieval Decision:** **TF-IDF (`src/rag/retriever.py`) is the selected default production retriever.** Experimental dense semantic retrieval (`src/rag/semantic_retriever.py`, `all-MiniLM-L6-v2` + FAISS `IndexFlatIP`) remains available when explicitly selected (`retrieval_backend="semantic"`) and is **not loaded by default**. No hybrid retrieval is currently implemented or required.

### Metric Taxonomy: Retrieval vs. Evidence Sufficiency vs. Generation Quality

- **Retrieval Quality (`Recall@K`, `MRR`, Task 4.2B / 4.2H):** Measures whether relevant KB documents appear near the top of the ranked list (`retrieval_eval.jsonl`). High retrieval similarity does not mean a query is answerable or that the top document contains enough evidence.
- **Evidence Sufficiency (`Accuracy`, `False Answer Rate`, `False Abstention Rate`, Task 4.2D):** Measures whether the retrieved evidence justifies answering (`ANSWER`) vs. abstaining/escalating (`ABSTAIN`/`ESCALATE`) on `evidence_eval.jsonl`.
- **Generation & Citation Quality (`Required-Fact Coverage`, `Grounded Response Rate`, `Citation Validity Rate`, Task 4.2E):** Measures whether `ANSWERED` responses extract supported facts and emit traceable KB citations on `generation_eval.jsonl`. Citation validity confirms source traceability, not semantic entailment or complete factual correctness.

---

## B. Knowledge Base Foundation (Task 4.2A)

- **Location & Format:** `data/knowledge_base/knowledge_base.jsonl` (`18` UTF-8 JSONL records, sorted deterministically by `document_id`), validated by `src/rag/schemas.py` and `src/rag/knowledge_base.py`.
- **Domain Coverage (5 Domains):**
  - `Billing` (`4` articles): `KB-BILL-001` to `KB-BILL-004`
  - `Technical` (`4` articles): `KB-TECH-001` to `KB-TECH-004`
  - `Account` (`3` articles): `KB-ACCT-001` to `KB-ACCT-003`
  - `Service` (`4` articles): `KB-SERV-001` to `KB-SERV-004`
  - `General` (`3` articles): `KB-GEN-001` to `KB-GEN-003`
- **Schema & Validation:** Every `KBDocument` requires `document_id` (matching `^KB-(BILL|TECH|ACCT|SERV|GEN)-\d{3}$`), `domain`, `title`, `summary`, `content`, `keywords`, `source` (`internal_support_kb`), and `version` (`1.0`). `validate_knowledge_base()` verifies uniqueness, deterministic ordering, and zero PII/secrets.
- **Limitations:** Synthetic internal support prototype (`18` focused articles, 3–4 per domain); does not cover every regional tax policy, pricing tier detail, or edge-case product SKU.

---

## C. Retrieval Architecture & Evaluation Quality Audit (Tasks 4.2B–4.2C)

### TF-IDF Retriever (`src/rag/retriever.py`)

TF-IDF retrieval is an unsupervised lexical vector-space baseline (not a trained ML classification model):
- **Preprocessing (`normalize_query`):** NFKC Unicode normalization, lowercasing, whitespace normalization, preserving negations (`not`, `cannot`, `can't`, `no`), with no aggressive stemming.
- **Document Representation (`build_document_representation`):** Concatenated normalized `title + summary + content + keywords`.
- **Vectorization & Scoring:** scikit-learn `TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1)` + `linear_kernel` cosine similarity over L2-normalized vectors.
- **Deterministic Ranking:** Sorted by `(-score, document_id)` ascending so ties are reproducible.

### Frozen Benchmark Results (`data/knowledge_base/retrieval_eval.jsonl`, 60 Queries)

Evaluated via `src/rag/evaluation.py` on `55` answerable queries (plus `5` `in_domain_unsupported` queries analyzed separately):
- **Recall@1:** `0.8545` (`47 / 55`)
- **Recall@3:** `0.9636` (`53 / 55`)
- **Recall@5:** `0.9636` (`53 / 55`)
- **Positive-Evidence Recall@1 / @3 / @5 (`score > 0`):** `0.8545 / 0.9636 / 0.9636`
- **MRR:** `0.9060`
- **Warm Latency (Task 4.2B):** Mean `0.6316 ms`, Median `0.5983 ms`, P95 `0.9332 ms`

### Retrieval Evaluation Quality Audit (Task 4.2C)

All `60` queries were audited read-only in `reports/rag/task_4_2c_retrieval_evaluation_quality_audit.md`:
- **Query Independence:** `0` copy-like queries; mean token overlap `0.4898`, median `0.4545` (`Low <0.20`: 2, `Moderate 0.20–0.45`: 25, `High >0.45`: 28; `11` queries `>0.65` were `6` short 2-word queries and `5` direct queries).
- **Benchmark Decision:** Frozen as the official retrieval benchmark (`FREEZE CURRENT BENCHMARK`).
- **Key Observation for Abstention:** In-domain unsupported queries still produced positive TF-IDF similarity (`0.0868–0.1837`; e.g., `RAG-Q057` at `0.1837`, exceeding the answerable median `0.1505`), proving that similarity scores alone cannot drive abstention.

> **Metric Scope Note:** `Recall@K` and `MRR` measure retrieval ranking quality only; they do not measure evidence sufficiency, grounding, or final answer correctness.

---

## D. Evidence Sufficiency & Abstention (Task 4.2D)

`EvidenceAssessor` (`src/rag/evidence.py`) sits between retrieval and generation to decide `ANSWER`, `ABSTAIN`, or `ESCALATE` using corpus-derived, non-hardcoded signals:
- **Signals:** `top1_score`, `top2_score`, `topk_mean_score`, `score_gap`, `relative_gap`, `high_scoring_count`, `domain_consistency`, `top1_content_coverage`, `topk_content_coverage`, `oov_content_ratio`, `specific_term_coverage`, `idf_weighted_coverage`, and `evidence_conflict`.
- **Dataset & Split (`data/knowledge_base/evidence_eval.jsonl`, 85 Queries):**
  - `dev = 25` (`10` answerable, `11` unsupported, `4` ambiguous) — used with `val` for threshold calibration.
  - `val = 20` (`8` answerable, `9` unsupported, `3` ambiguous) — validated thresholds (`dev+val` accuracy `43/45 = 95.56%`).
  - **`test = 40` (held-out):** `17` `ANSWER`, `18` `unsupported_in_domain` (`ABSTAIN`), `5` `ambiguous_insufficient` (`ABSTAIN`). Thresholds were frozen prior to `test` evaluation.

| Split | `n` | Accuracy | Answer Prec / Rec | Abstain Prec / Rec / F1 | **False Answer Rate** | False Abstain Rate |
|---|---:|---:|---|---|---:|---:|
| `dev` | 25 | 0.9600 | 1.0000 / 0.9000 | 0.9375 / 1.0000 / 0.9677 | **0.0000** (0/15) | 0.1000 (1/10) |
| `val` | 20 | 0.9500 | 0.8889 / 1.0000 | 1.0000 / 0.9167 / 0.9565 | **0.0833** (1/12) | 0.0000 (0/8) |
| **`test` (held-out)** | **40** | **0.8250** | **0.7500 / 0.8824** | **0.9000 / 0.7826 / 0.8372** | **0.2174** (5/23) | **0.1176** (2/17) |
| **Full** | 85 | 0.8941 | 0.8421 / 0.9143 | 0.9362 / 0.8800 / 0.9072 | 0.1200 (6/50) | 0.0857 (3/35) |

- **Known Weaknesses:**
  1. Underspecified 1–2 content-token queries (`EV-082`, `EV-084`, `EV-085` in `test`) can pass coverage thresholds because 100% of their 1–2 generic tokens appear in a KB article.
  2. Queries asking for an unstated sub-fact within a covered topic (`EV-053` in `val`, `EV-064`, `EV-070` in `test`) can achieve >50% lexical coverage while still lacking the exact answer.
  3. Synonym/inflection mismatches (`EV-002` in `dev`, `EV-019` in `test`) trigger OOV abstention.

---

## E. Grounded Response Generation & Verifiable Citations (Task 4.2E)

`GroundedGenerator` (`src/rag/generator.py`) implements deterministic, evidence-gated response assembly with **zero external LLM API or API key requirements**:
- **Approach:** Deterministic extractive/template-based `ExtractiveClaimBackend` (behind a pluggable `ClaimGeneratorBackend` protocol) selects query-relevant sentences and critical limitation/escalation warnings from selected KB articles.
- **Evidence & Claim Validation:**
  - Never overrides `ABSTAIN` (`ABSTAINED`) or `ESCALATE` (`ESCALATED`).
  - `validate_claim_grounding` verifies every candidate statement via normalized substring containment or `>= 0.85` content-token containment plus `100%` numeric-token preservation; unsupported claims are stripped (`unsupported_claims`), falling back to `ABSTAINED` if zero supported claims remain.
  - `validate_citations` ensures every citation matches an actual KB document that was both retrieved and selected by `EvidenceAssessor`. Abstentions and escalations emit `[]` citations.
- **Dataset (`data/knowledge_base/generation_eval.jsonl`, 78 Queries):** `dev = 22`, `val = 20`, held-out `test = 36`.

| Metric | `dev` (n=22) | `val` (n=20) | **`test` (held-out, n=36)** | Full (n=78) |
|---|---:|---:|---:|---:|
| Answerable Response / Correct Answer Rate | 0.8182 | 0.8000 | **0.8333** | 0.8205 |
| Correct Abstention Rate | 0.9091 | 0.9000 | **0.8889** | 0.8974 |
| Incorrect Answer Rate | 0.0909 | 0.1000 | **0.1111** (2/18) | 0.1026 (4/39) |
| Incorrect Abstention Rate | 0.1818 | 0.2000 | **0.1667** (3/18) | 0.1795 (7/39) |
| Required-Fact Coverage | 0.7727 | 0.6000 | **0.8056** | 0.7436 |
| Grounded Response Rate | 1.0000 | 1.0000 | **1.0000** | 1.0000 |
| Supported / Unsupported Claim Rate | 1.0000 / 0.0000 | 1.0000 / 0.0000 | **1.0000 / 0.0000** | 1.0000 / 0.0000 |
| Citation Validity Rate | 1.0000 | 1.0000 | **1.0000** | 1.0000 |
| Citation Precision / Recall / F1 | 1.00 / 0.8182 / 0.90 | 1.00 / 0.80 / 0.8889 | **1.00 / 0.8333 / 0.9091** | 1.00 / 0.8205 / 0.9014 |
| Human Escalation Recall | 0.6667 | 0.5000 | **0.2500** (1/4) | 0.4444 (4/9) |

- **Limitations:** `validate_claim_grounding` checks lexical/numeric containment, not semantic entailment; `citation_validity_rate = 1.0` confirms citation traceability to retrieved KB docs, not semantic answer completeness. Extractive phrasing prioritizes faithfulness over conversational fluency.

---

## F. End-to-End RAG Pipeline (Task 4.2F)

`RAGPipeline.resolve(query)` (`src/rag/pipeline.py`) orchestrates all stages deterministically:

```text
Customer Query
  ↓
Input Validation (empty / whitespace / non-string guard)
  ↓
Retrieval (TF-IDF default; Semantic optional)
  ↓
Evidence Sufficiency Assessment (Task 4.2D: ANSWER / ABSTAIN / ESCALATE)
  ↓
Grounded Response Generation (Task 4.2E: ExtractiveClaimBackend)
  ↓
Citation Validation (KB + retrieved + selected intersection)
  ↓
RAGPipelineResult (ANSWERED | ABSTAINED | ESCALATED)
```

**Integration Evaluation Results (`evaluate_pipeline`, Task 4.2F):**

> **Dataset Overlap Note:** The `Representative Cross-Dataset Sample (n=60)` consists of the first `20` queries from each of `retrieval_eval.jsonl`, `evidence_eval.jsonl`, and `generation_eval.jsonl`. These four suites overlap and **must not** be summed or aggregated as `283` independent queries.

| Suite | `n` | `ANSWERED` / `ABSTAINED` / `ESCALATED` | Correct Ans | Correct Abst | Incorrect Ans | Incorrect Abst | Citation Validity | Unsupported Claims | Avg Latency |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| Representative Cross-Dataset Sample | 60 | 42 / 16 / 2 | 42 / 51 | 9 / 9 | **0** | 9 | **1.0000** (44/44) | **0** | **1.5956 ms** |
| Retrieval Benchmark Integration | 60 | 23 / 34 / 3 | 23 / 55 | 5 / 5 | **0** | 32 | **1.0000** (24/24) | **0** | **1.5372 ms** |
| Evidence Benchmark Integration | 85 | 38 / 44 / 3 | 32 / 35 | 44 / 50 | 6 | 3 | **1.0000** (40/40) | **0** | **1.5537 ms** |
| Generation Benchmark Integration | 78 | 36 / 37 / 5 | 32 / 39 | 35 / 39 | 4 | 7 | **1.0000** (36/36) | **0** | **1.5321 ms** |

---

## G. Experimental Semantic Retrieval (Tasks 4.2G & 4.2G.1)

`SemanticRetriever` (`src/rag/semantic_retriever.py`) provides an experimental dense retrieval backend:
- **Model:** `sentence-transformers/all-MiniLM-L6-v2` (`384`-dimensional embeddings, L2-normalized `float32`).
- **Index:** `faiss.IndexFlatIP(384)` over unit-normalized vectors (mathematically equivalent to cosine similarity), with NaN/Inf/zero-norm exclusion, deterministic `(-score, document_id)` tie-breaking, and `save_index` / `load_index` metadata validation.
- **Local Execution & Environment Verification (Task 4.2G.1):** Verified in a project `.venv` on `D:` created with `--system-site-packages` (reusing base Python `3.13.5` packages `numpy==2.1.3`, `scikit-learn==1.6.1`, `pytest==8.3.4` while installing `sentence-transformers==6.3.0`, `faiss-cpu==1.16.1`, `torch==2.15.0+cpu`, and `transformers==5.26.0` on `D:`, with `HF_HOME=D:\huggingface_cache` and `HF_HUB_OFFLINE=1`). No external API key is required.
- **Distinction from TF-IDF:** TF-IDF uses sparse lexical n-grams with sub-millisecond vectorization; Semantic retrieval uses dense neural embeddings that capture paraphrases at higher compute/startup cost.

---

## H. Comparative Evaluation: TF-IDF vs. Semantic Retrieval (Task 4.2H)

Measured on the frozen `60`-query `retrieval_eval.jsonl` benchmark (`55` answerable, `5` unsupported; `10` latency repetitions = `600` timed warm queries per retriever; `reports/rag/task_4_2h_comparison_results.json`):

### Overall Comparison (`n = 55` Answerable)

| Metric | TF-IDF | Semantic | Difference (Semantic − TF-IDF) |
|---|---:|---:|---:|
| **Recall@1** (`n=55`) | `0.8545` | `0.9273` | `+0.0727` |
| **Recall@3** (`n=55`) | `0.9636` | `1.0000` | `+0.0364` |
| **Recall@5** (`n=55`) | `0.9636` | `1.0000` | `+0.0364` |
| **MRR** (`n=55`) | `0.9060` | `0.9576` | `+0.0516` |
| **Warm Mean Latency** (`600` queries) | **`0.6666 ms`** | `8.0008 ms` | `+7.3342 ms` (~12.0× slower) |
| **Warm Median Latency** (`600` queries) | **`0.6380 ms`** | `7.8437 ms` | `+7.2057 ms` (~12.3× slower) |
| **Warm P95 Latency** (`600` queries) | **`0.9253 ms`** | `10.2145 ms` | `+9.2892 ms` (~11.0× slower) |
| **Build / Load Time** | **`6.5768 ms`** | `6762.0976 ms` | `+6755.52 ms` |

### Per-Domain & Query-Type Breakdown (`Recall@1` / `MRR`)

- **By Domain:** TF-IDF led on `Billing` (`1.0000 / 1.0000` vs `0.8667 / 0.9111`) and `General` (`0.8571 / 0.9286` vs `0.7143 / 0.8571`); Semantic led on `Service` (`1.0000 / 1.0000` vs `0.5455 / 0.6814`), `Technical` (`1.0000 / 1.0000` vs `0.9091 / 0.9545`), and `Account` (`1.0000 / 1.0000` vs `0.9091 / 0.9394`).
- **By Query Type (`Recall@1`):** Semantic led on `paraphrase` (`0.9333` vs `0.8000`), `ambiguous_answerable` (`1.0000` vs `0.6000`), and `direct` (`1.0000` vs `0.9333`); both tied on `short` (`1.0000`) and `spelling_noisy` (`0.7500`); TF-IDF led on `multi_complaint` (`1.0000` vs `0.8000`).
- **Unsupported Queries (`n=5`):** Both returned `5/5` positive scores (`0.0868–0.1837` TF-IDF; `0.3255–0.4060` Semantic).
- **Statistical Interpretation (`n=55`, 2,000 Paired Bootstrap Resamples, `seed=42`):**
  - Paired Win/Tie/Loss (`Recall@1` & `MRR`): Semantic `7` wins, `45` ties, TF-IDF `3` wins.
  - All 95% bootstrap CIs of `(Semantic − TF-IDF)` include `0`: `Recall@1` `[-0.0364, +0.1818]`, `Recall@3` `[0.0000, +0.0909]`, `Recall@5` `[0.0000, +0.0909]`, `MRR` `[-0.0182, +0.1287]`. **Statistical superiority of semantic retrieval is not established on this benchmark.**
- **Pipeline Diagnostic (`n=60`):** TF-IDF pipeline `23 ANSWERED / 34 ABSTAINED / 3 ESCALATED` (`1.5798 ms` avg); Semantic pipeline `24 ANSWERED / 34 ABSTAINED / 2 ESCALATED` (`17.4657 ms` avg), both with `0` incorrect answers and `1.0000` citation validity.

---

## I. Final Production Decision

- **Default Production Retriever:** **TF-IDF (`src/rag/retriever.py`) is the selected default production retriever** (`RAGPipeline` defaults to `retrieval_backend="tfidf"`).
- **Experimental Alternative:** **Semantic retrieval (`src/rag/semantic_retriever.py`) remains available as an experimental alternative** (`retrieval_backend="semantic"`) and **must not be loaded by default**.
- **No Hybrid Retrieval:** No hybrid retrieval is currently implemented or required.
- **Engineering Trade-Off:** TF-IDF is not claimed to be universally superior to semantic retrieval. While semantic retrieval improved `Recall@5` (`1.0000` vs `0.9636`) and paraphrase/`Service` rankings, it is ~12× slower (`8.00 ms` vs `0.67 ms` warm mean, plus `~6.76 s` startup load). Moreover, all paired bootstrap 95% confidence intervals for `(Semantic − TF-IDF)` include `0` (`Recall@1`: `[-0.0364, +0.1818]`, `Recall@3`/`Recall@5`: `[0.0000, +0.0909]`, `MRR`: `[-0.0182, +0.1287]`), meaning the observed point-estimate differences on `n=55` queries may reflect sampling variability rather than a statistically reliable advantage. Under the frozen lexical evidence gate, semantic retrieval also yielded only `+1` additional `ANSWERED` response (`24` vs `23`). Retaining TF-IDF as the default balances speed, determinism, lightweight deployment, and safety.

---

## J. Limitations and Future Improvements

1. **Lexical & OOV Sensitivity:** TF-IDF and Task 4.2D `EvidenceAssessor` struggle with synonyms and zero-overlap paraphrases (`RAG-Q016..Q020`, `EV-002`, `EV-019`).
2. **Heavy Spelling Errors:** Severe typos (`chargd twise`, `duplicat subscrption`) degrade both retrieval and OOV safety gates (`0.7500` Recall@1 for both retrievers on `spelling_noisy`).
3. **Multi-Complaint Escalation:** Two-topic complaints can still route to `ANSWER` on the dominant topic instead of `ESCALATED` (`4 / 9` escalation recall in Task 4.2E).
4. **Short & Underspecified Queries:** 1–2 generic-token queries (`"What are the limits?"`) can pass lexical coverage checks and cause false answers (`EV-082`, `EV-084`, `EV-085`).
5. **Lexical/Numeric Grounding vs. Semantic Entailment:** `validate_claim_grounding` verifies lexical/numeric overlap rather than true NLI entailment.
6. **Template-Based Fluency:** Extractive sentence concatenation maximizes faithfulness over conversational polish.
7. **Small KB & Benchmark Size:** `18` KB articles and `55–85` query benchmarks limit statistical power (`95%` bootstrap CIs remain wide).

---

## K. Final Conclusion

The completed RAG subsystem (`src/rag/`, `162` passing tests across the repository) provides a **deterministic, offline, auditable internal customer-support resolution pipeline**. It answers covered questions from its `18`-document internal support knowledge base with `100%` citation traceability (`citation_validity_rate = 1.0000` confirms that every emitted citation matches an actual retrieved and selected KB article, though citation validity alone does not prove semantic entailment or complete answer sufficiency) and safely abstains or escalates when evidence is missing, insufficient, or conflicting. It is **not** a general-purpose internet question-answering system and does not claim open-domain knowledge or semantic NLI verification beyond its documented internal KB and deterministic rules.
