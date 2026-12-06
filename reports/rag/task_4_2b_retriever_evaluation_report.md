# Task 4.2B — RAG Retriever Foundation & Rigorous Retrieval Evaluation Report

## 1. Objective

Implement a deterministic TF-IDF + cosine similarity retriever over the frozen Task 4.2A knowledge base (18 documents) and evaluate it on an independent 60-query benchmark.

## 2. Architecture Position

`Ticket -> Frozen ML & Decision Engine -> [Task 4.2B: TF-IDF Retriever] -> (Future: Abstention & Grounded Generation)`

## 3. Retriever Design

- `TFIDFRetriever` (`src/rag/retriever.py`): scikit-learn `TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1)` + `linear_kernel` cosine similarity.

## 4. Preprocessing

- NFKC Unicode normalization, lowercasing, whitespace normalization, preserving negations (`not`, `cannot`, `can't`, `no`). No aggressive stemming.

## 5. Retrieval Representation

- Concatenated `title + summary + content + keywords` (normalized), excluding all evaluation labels.

## 6. Tie-Breaking Strategy

- Deterministic ranking by `(-score, document_id)` ascending. Zero-score ties are excluded from `Positive-Evidence Recall@K`.

## 7. Evaluation Dataset Design

- `data/knowledge_base/retrieval_eval.jsonl` (60 independent queries: 55 answerable, 5 in-domain unsupported).

## 8. Evaluation Dataset Distribution

- **Query Types:** {'ambiguous_answerable': 5, 'direct': 15, 'in_domain_unsupported': 5, 'multi_complaint': 5, 'paraphrase': 15, 'short': 7, 'spelling_noisy': 8}

## 9. Lexical-Overlap Audit

- **Mean Token Overlap:** 0.4898 | **Median:** 0.4545
- **Buckets:** {'Low (<0.20)': 2, 'Moderate (0.20-0.45)': 25, 'High (>0.45)': 28}

## 10. Recall@1
- **Recall@1:** `0.8545`

## 11. Recall@3
- **Recall@3:** `0.9636`

## 12. Recall@5
- **Recall@5:** `0.9636`

## 13. Positive-Evidence Recall@1/3/5 (`score > 0`)
- **Positive-Evidence Recall@1 / @3 / @5:** `0.8545` / `0.9636` / `0.9636`

## 14. MRR
- **Mean Reciprocal Rank (MRR):** `0.9060`

## 15. Per-Domain Metrics

| Domain | Count | Recall@1 | Recall@3 | Recall@5 | Pos-Recall@1 | Pos-Recall@5 | MRR |
|---|---:|---:|---:|---:|---:|---:|---:|
| Billing | 15 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| Technical | 11 | 0.9091 | 1.0000 | 1.0000 | 0.9091 | 1.0000 | 0.9545 |
| Account | 11 | 0.9091 | 1.0000 | 1.0000 | 0.9091 | 1.0000 | 0.9394 |
| Service | 11 | 0.5455 | 0.8182 | 0.8182 | 0.5455 | 0.8182 | 0.6814 |
| General | 7 | 0.8571 | 1.0000 | 1.0000 | 0.8571 | 1.0000 | 0.9286 |

## 16. First-Relevant-Rank Analysis

- **Rank 1 Hits:** 47 / 55
- **Rank > 1 or Not Retrieved:** 8

## 17. Answerable Score Distribution (Top-1 Cosine Similarity)

- Min: `0.055927` | Median: `0.150460` | Max: `0.390918`

## 18. Unsupported Score Distribution (Top-1 Cosine Similarity)

> Unsupported-query retrieval analysis is not yet an abstention evaluation.

- Min: `0.086816` | Median: `0.139166` | Max: `0.183693`

## 19. Retrieval Latency

- Mean: `0.6316 ms` | Median: `0.5983 ms` | P95: `0.9332 ms`

## 20. Failure Analysis (Rank > 1)

| Query ID | Type | Domain | Relevant IDs | First Rank | Top-1 ID (Score) | Query |
|---|---|---|---|---:|---|---|
| RAG-Q010 | direct | Service | KB-SERV-001 | 2 | KB-SERV-002 (0.1752) | I want to cancel my subscription before the next renewal. |
| RAG-Q025 | paraphrase | Service | KB-SERV-001 | 2 | KB-SERV-002 (0.1176) | Please end my membership so I am not billed again next cycle. |
| RAG-Q026 | paraphrase | Service | KB-SERV-002 | 16 | KB-BILL-001 (0.0975) | If I move to a lower tier today, when do I lose the extra tools? |
| RAG-Q027 | paraphrase | Service | KB-SERV-003 | 10 | KB-SERV-002 (0.0912) | The courier says my box arrived, yet nothing is at my front door. |
| RAG-Q037 | spelling_noisy | Service | KB-SERV-001 | 3 | KB-TECH-001 (0.0764) | Cancle my servce and stop renwal. |
| RAG-Q038 | spelling_noisy | General | KB-GEN-002 | 2 | KB-GEN-001 (0.0960) | Wich prodct tier is bst for a small shop? |
| RAG-Q051 | ambiguous_answerable | Technical | KB-TECH-001 | 2 | KB-BILL-004 (0.1432) | The payment machine at our store isn't working and customers can't pay. |
| RAG-Q053 | ambiguous_answerable | Account | KB-ACCT-001, KB-ACCT-002 | 3 | KB-SERV-001 (0.1216) | Something is wrong with my access and I can't get in. |

## 21. Limitations

- Lexical TF-IDF struggles with heavy spelling noise (`passwrod`, `chargd twise`) and zero-overlap paraphrases.

## 22. What This Task Proves

- Deterministic TF-IDF retrieval over the 18-doc KB is fast (<1 ms/query) and provides a transparent, reproducible lexical baseline.

## 23. What This Task Does NOT Prove

> Retrieval performance does not establish response grounding or citation accuracy. Those require generated-response evaluation in later tasks.

## 24. Next RAG Stage

**Task 4.2C — Evidence Sufficiency / Abstention & Grounded Response Generation.**
