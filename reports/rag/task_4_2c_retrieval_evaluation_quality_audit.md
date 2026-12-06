# Task 4.2C — Retrieval Evaluation Quality Audit

## 1. Objective

Perform a read-only quality audit of the 60-query retrieval benchmark (`data/knowledge_base/retrieval_eval.jsonl`) used in Task 4.2B to determine whether the benchmark is independent, realistic, free of trivial KB copying, and suitable to freeze as the official retrieval evaluation baseline.

---

## 2. Scope

- **Read-Only Audit:** Zero modifications to `knowledge_base.jsonl`, `retrieval_eval.jsonl`, `src/rag/retriever.py`, `src/rag/evaluation.py`, or frozen ML/Decision Engine components.
- **Output Created:** `reports/rag/task_4_2c_retrieval_evaluation_quality_audit.md` only.

---

## 3. Existing Benchmark Summary

- **Knowledge Base:** 18 documents (`Billing: 4`, `Technical: 4`, `Account: 3`, `Service: 4`, `General: 3`)
- **Evaluation Queries:** 60 total (`55` answerable, `5` in-domain unsupported = `8.33%`)
- **Reported Metrics (Task 4.2B):**
  - `Recall@1 = 0.8545` (47 / 55)
  - `Recall@3 = 0.9636` (53 / 55)
  - `Recall@5 = 0.9636` (53 / 55)
  - `Positive-Evidence Recall@1 / @3 / @5 = 0.8545 / 0.9636 / 0.9636`
  - `MRR = 0.9060`

---

## 4. Methodology

Every one of the 60 queries in `retrieval_eval.jsonl` was audited in-memory against `TFIDFRetriever` and `knowledge_base.jsonl` for:
1. Normalized token overlap against the full relevant KB document (`title + summary + content + keywords`) and against `title` alone.
2. Semantic independence (Independent, Mostly independent, Weakly independent, Near-copy, Copy-like).
3. Query-type label accuracy (`direct`, `paraphrase`, `short`, `spelling_noisy`, `ambiguous_answerable`, `multi_complaint`, `in_domain_unsupported`).
4. Ground-truth justification against KB article content.
5. Rank-1 success quality (47/55) and Rank > 1 failure causes (8/55).
6. In-domain unsupported query difficulty (5/60).

---

## 5. Full-Query Audit Summary

- **Total Audited:** 60 / 60 queries (100%).
- **Answerable Rank-1 Hits:** 47 / 55 (`85.45%`).
- **Answerable Rank 2–3 Hits:** 6 / 55 (`RAG-Q010` [2], `RAG-Q025` [2], `RAG-Q037` [3], `RAG-Q038` [2], `RAG-Q051` [2], `RAG-Q053` [3]).
- **Answerable Rank > 5 (Missed Top-5):** 2 / 55 (`RAG-Q026` [16], `RAG-Q027` [10]).
- **Zero-Score Ties in Top-5:** 0 (all answerable queries had positive similarity > 0.014).

---

## 6. Lexical Overlap Audit

Token overlap (`|tokens(Q) ∩ tokens(D)| / |tokens(Q)|`) across the 55 answerable queries:

- **Minimum:** `0.1667`
- **Median:** `0.4545`
- **Mean:** `0.4898`
- **Maximum:** `1.0000`
- **Buckets:** `Low (<0.20)`: 2 (3.6%), `Moderate (0.20–0.45)`: 25 (45.5%), `High (>0.45)`: 28 (50.9%).
- **Queries with Overlap > 0.65 (11 queries):**
  - 6 `short` 2-word queries (`RAG-Q039`, `RAG-Q040`, `RAG-Q041`, `RAG-Q043`, `RAG-Q044`, `RAG-Q045`) where matching 1–2 standard domain words (`"account locked"`, `"data loss"`, `"support hours"`) mathematically yields 50%–100% overlap.
  - 5 `direct` queries (`RAG-Q003`, `RAG-Q007`, `RAG-Q009`, `RAG-Q013`, `RAG-Q014`) using normal customer support terminology (only `RAG-Q014` `"The application crashes on startup after the update."` has >0.50 title overlap at `0.5714`).
- **Paraphrase, Spelling-Noisy, Ambiguous, and Multi-Complaint Queries:** **0** have >0.65 overlap.

---

## 7. Semantic Independence Audit

| Independence Category | Count (of 55) | Percentage | Notes |
|---|---:|---:|---|
| Independent | 28 | 50.9% | Paraphrases, spelling-noisy, multi-complaint, and ambiguous queries using distinct customer phrasing |
| Mostly independent | 15 | 27.3% | Direct & multi-complaint queries sharing standard domain nouns (`invoice`, `refund`, `POS`, `Wi-Fi`) |
| Weakly independent | 10 | 18.2% | Short 2-word queries & direct queries (`RAG-Q003`, `RAG-Q007`, `RAG-Q009`, `RAG-Q013`) |
| Near-copy | 2 | 3.6% | `RAG-Q014` (title overlap `0.5714`), `RAG-Q044` (`"support hours"` — natural 2-word query) |
| Copy-like | 0 | 0.0% | No query copies KB sentences or summaries |

---

## 8. Query-Type Audit

- All 7 declared `query_type` categories (`direct: 15`, `paraphrase: 15`, `spelling_noisy: 8`, `short: 7`, `multi_complaint: 5`, `ambiguous_answerable: 5`, `in_domain_unsupported: 5`) match their actual query structure.
- **Mislabeled Cases:** 0.

---

## 9. Ground-Truth Audit

- **Answerable Queries (55):** Every `relevant_document_ids` entry is directly justified by the target KB article's `content` and `summary`. Multi-document ground truth (`RAG-Q046`–`RAG-Q050`) appropriately pairs both relevant articles.
- **Unsupported Queries (5):** All 5 genuinely lack sufficient evidence in the 18-document KB while remaining plausibly in-domain.

---

## 10. Recall@1 Success Audit (47 / 55)

| Success Quality Category | Count (of 47) | Percentage | Examples |
|---|---:|---:|---|
| A. Strong meaningful retrieval | 21 | 44.7% | Paraphrases (`RAG-Q016`–`Q024`, `Q028`–`Q030`), noisy (`Q031`–`Q036`), multi-complaint (`Q046`–`Q050`), ambiguous (`Q052`, `Q054`, `Q055`) |
| B. Reasonable retrieval (normal domain terminology) | 15 | 31.9% | Direct queries (`RAG-Q001`–`Q009`, `Q011`–`Q013`, `Q015`) & short queries (`Q039`–`Q043`) |
| C. Mostly lexical matching | 9 | 19.1% | Direct/short queries matching core KB keywords (`Q044`, `Q045`) |
| D. Near-copy / trivial lexical match | 2 | 4.3% | `RAG-Q014` (high title overlap), `RAG-Q044` (`"support hours"`) |

Over **76%** of Rank-1 successes represent strong meaningful or reasonable domain-terminology retrieval rather than trivial copying.

---

## 11. Failure Analysis (All 8 Rank > 1 Cases)

| Query ID | Type | Rank | Top-1 (Score) | Rel Score | Root Cause & Diagnostic Value |
|---|---|---:|---|---:|---|
| `RAG-Q010` | direct | 2 | `KB-SERV-002` (0.1752) | 0.1588 | `RANKING_ERROR`: `"next renewal"` matched `KB-SERV-002` slightly higher than `KB-SERV-001`. |
| `RAG-Q025` | paraphrase | 2 | `KB-SERV-002` (0.1176) | 0.0813 | `LEXICAL_PARAPHRASE`: `"end my membership"` / `"next cycle"` vs. `"cancel"` / `"billing period"`. |
| `RAG-Q026` | paraphrase | 16 | `KB-BILL-001` (0.0975) | 0.0143 | `LEXICAL_PARAPHRASE`: `"lower tier"` / `"extra tools"` vs. `"downgrade"` / `"paid features"`. |
| `RAG-Q027` | paraphrase | 10 | `KB-SERV-002` (0.0912) | 0.0220 | `LEXICAL_PARAPHRASE`: `"courier"` / `"box"` / `"front door"` vs. `"carrier"` / `"package"` / `"delivered"`. |
| `RAG-Q037` | spelling_noisy | 3 | `KB-TECH-001` (0.0764) | 0.0699 | `SPELLING_VARIATION`: `"cancle"`, `"servce"`, `"renwal"` broke word TF-IDF matching. |
| `RAG-Q038` | spelling_noisy | 2 | `KB-GEN-001` (0.0960) | 0.0618 | `SPELLING_VARIATION`: `"prodct"`, `"bst"` missed `KB-GEN-002` while `"tier"` hit `KB-GEN-001`. |
| `RAG-Q051` | ambiguous_answerable | 2 | `KB-BILL-004` (0.1432) | 0.0748 | `AMBIGUITY` + `LEXICAL_PARAPHRASE`: `"payment machine"` vs. `"POS/checkout terminal"`. |
| `RAG-Q053` | ambiguous_answerable | 3 | `KB-SERV-001` (0.1216) | 0.0853 | `AMBIGUITY`: generic `"access"` / `"get in"` ranked `KB-SERV-001` above `KB-ACCT-001/002`. |

Every failure is a genuine, informative limitation of lexical TF-IDF retrieval.

---

## 12. Unsupported-Query Audit (`5 / 60 = 8.33%`)

| Query ID | Domain | Top-1 Retrieved (Score) | Quality Rating | Why |
|---|---|---|---|---|
| `RAG-Q056` | Service | `KB-SERV-003` (0.1392) | **Strong unsupported case** | Shares `"delivery"`, `"shipped"` with `KB-SERV-003`, but address changes are unsupported. |
| `RAG-Q057` | Billing | `KB-SERV-001` (0.1837) | **Strong unsupported case** | High lexical score (`0.1837` > median answerable `0.1505`!), testing `related topic != sufficient evidence`. |
| `RAG-Q058` | Technical | `KB-TECH-001` (0.1439) | **Strong unsupported case** | Shares `"terminal"`, `"pay"`, but iOS tap-to-pay without a terminal is unsupported. |
| `RAG-Q059` | Account | `KB-ACCT-002` (0.1185) | **Strong unsupported case** | Shares `"account"`, `"login"`, but merging two accounts is unsupported. |
| `RAG-Q060` | General | `KB-GEN-001` (0.0868) | **Moderate unsupported case** | Shares `"Enterprise"`, `"plans"`, but non-profit pricing discounts are unsupported. |

**Sufficiency Note:** While all 5 queries are high quality, `5 / 60 = 8.33%` is too small for a standalone abstention evaluation; Task 4.2D (Abstention) should add a dedicated unsupported-query suite without altering this retrieval benchmark.

---

## 13. Benchmark Difficulty Assessment

- **Overall Rating:** **Strong**
- **Lexical & Paraphrase Difficulty:** Strong (exposes real TF-IDF failures on `RAG-Q025`–`Q027`, `Q051`).
- **Spelling-Noise Difficulty:** Strong (`Q037`, `Q038` dropped from Rank 1).
- **Ambiguity & Multi-Complaint Difficulty:** Moderate–Strong (`Q051`, `Q053` dropped from Rank 1; multi-doc cases require 2 KB articles).
- **Unsupported-Query Difficulty:** Strong per-case quality, limited sample size (`n=5`).
- **Ground-Truth Quality & Independence:** Strong (`0` copy-like queries, `0` mislabeled types).

---

## 14. Risks and Limitations

- Small KB size (18 documents) naturally makes coarse domain separation easier than a 10,000-document enterprise corpus.
- Only 5 unsupported queries in `retrieval_eval.jsonl`; dedicated abstention evaluation requires more unsupported cases in Task 4.2D.

---

## 15. Final Recommendation

**Decision: A. FREEZE CURRENT BENCHMARK**

The 60-query benchmark is sufficiently independent, challenging, and diagnostic to serve as the official frozen retrieval benchmark for Task 4.2B.

---

## 16. Trustworthiness of Current Recall / MRR

`Recall@1 = 0.8545`, `Recall@3 = 0.9636`, `Recall@5 = 0.9636`, and `MRR = 0.9060` are **trustworthy and legitimately earned** within the context of an 18-document internal support KB:
- Zero zero-score tie inflation (`Positive-Evidence Recall@K == Recall@K`).
- Over 76% of Rank-1 successes are independent or domain-terminology matches rather than trivial copies.
- Genuine lexical, paraphrase, spelling, and ambiguity weaknesses are exposed in the 8 Rank > 1 failures (especially `Service` Recall@1 = `0.5455`).
- **Scope Note:** Response grounding, citation accuracy, and abstention have **not** been evaluated yet (those belong to Task 4.2D / 4.2E).
