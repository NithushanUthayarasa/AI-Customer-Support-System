# Task 4.2E — Grounded Response Generation & Verifiable Citations Report

## 1. Objective

Implement an evidence-gated, citation-verified grounded response generation layer (`src/rag/generator.py`) on top of the frozen Task 4.2A knowledge base (18 documents), frozen Task 4.2B `TFIDFRetriever`, and frozen Task 4.2D `EvidenceAssessor`. Every factual statement must be backed by retrieved KB evidence, every citation must be verifiable against the actual KB, and unsupported or ambiguous queries must abstain or escalate rather than fabricate answers.

---

## 2. Architecture

```text
Customer Query
  ↓
Frozen TFIDFRetriever (Task 4.2B) -> Top-K Candidates
  ↓
Frozen EvidenceAssessor (Task 4.2D) -> ANSWER / ABSTAIN / ESCALATE
  ↓
GroundedGenerator (Task 4.2E, src/rag/generator.py)
  ├─ Evidence-Gate Check (never overrides ABSTAIN or ESCALATE)
  ├─ ClaimGeneratorBackend (ExtractiveClaimBackend; pluggable via Protocol)
  ├─ Grounding Validator (validate_claim_grounding: substring/token/numeric checks)
  └─ Citation Validator (validate_citations: KB + retrieved + selected intersection)
  ↓
GenerationResult (ANSWERED | ABSTAINED | ESCALATED)
```

---

## 3. Generator Design

- **Interface:** `GroundedGenerator.generate(query, retrieved_documents, evidence_assessment, candidate_claims=None) -> GenerationResult`
- **Output Schema (`GenerationResult`):**
  - `status`: `"ANSWERED" | "ABSTAINED" | "ESCALATED"`
  - `response`: Grounded answer with inline source references, or safe abstention/escalation text
  - `citations`: List of `{"document_id", "document_title", "source"}`
  - `used_document_ids`: Ordered list of cited KB document IDs
  - `grounding_confidence`: Bounded confidence score combining evidence confidence and supported claim ratio
  - `supported_claims`: List of `{"claim", "document_id"}` evidence units
  - `unsupported_claims`: List of rejected statements removed before response assembly
  - `abstention_reason`: Structured reason code (`None` when `ANSWERED`)
- **Extensibility:** `ClaimGeneratorBackend` (`typing.Protocol`) decouples claim extraction (`ExtractiveClaimBackend`) from grounding/citation validation so an external LLM provider can be plugged in and subjected to the same deterministic verification gate in future work. No external LLM APIs or network calls are used.

---

## 4. Evidence Integration

`GroundedGenerator` strictly enforces Task 4.2D's `EvidenceAssessment`:
- `decision == "ABSTAIN"` -> returns `ABSTAINED` with `citations=[]`, `used_document_ids=[]`.
- `decision == "ESCALATE"` -> returns `ESCALATED` with `citations=[]`, `used_document_ids=[]`, instructing human specialist review.
- `decision == "ANSWER"` -> verifies `sufficient_evidence is True`, non-empty `retrieved_documents`, and non-empty valid `selected_document_ids` present in both `retrieved_documents` and `kb_by_id`.

---

## 5. Citation Validation Design

`validate_citations(...)` enforces that every emitted citation:
1. Exists in the loaded KB (`kb_by_id`).
2. Was actually returned by the retriever (`retrieved_doc_ids`).
3. Was selected by `EvidenceAssessor` (`allowed_doc_ids`).
4. Contributed at least one validated claim unit to the final response (`used_document_ids_ordered`).

Fabricated, unretrieved, or irrelevant document IDs are rejected. Abstention and escalation outputs emit `[]` citations.

---

## 6. Grounding Validation Methodology

`validate_claim_grounding(claim_text, doc_id, kb_by_id, allowed_doc_ids)` validates each candidate statement against the attributed KB document (`summary + content`):
1. Exact normalized substring containment, OR
2. Content-token containment `>= 0.85` AND **100% numeric-token preservation** (every number/timeline/count/price in the claim must exist in the attributed KB document).

Any statement failing validation is recorded in `unsupported_claims` and excluded from `response`. If zero supported claims remain, the generator falls back to `ABSTAINED` (`grounding_validation_failed`).

---

## 7. Evaluation Dataset Construction

Created `data/knowledge_base/generation_eval.jsonl` (**78 independently written cases**) spanning all 8 required categories:
- `direct_answerable` (19), `paraphrase` (8), `spelling_noisy` (5), `short` (7) -> `39` `ANSWERED`
- `unsupported_in_domain` (22), `ambiguous` (8) -> `30` `ABSTAINED`
- `multi_complaint` (4), `escalation_required` (5) -> `9` `ESCALATED`

---

## 8. Data Split Details

| Split | Total | `ANSWERED` | `ABSTAINED` | `ESCALATED` |
|---|---:|---:|---:|---:|
| `dev` | 22 | 11 | 8 | 3 |
| `val` | 20 | 10 | 8 | 2 |
| `test` (held-out) | 36 | 18 | 14 | 4 |
| **Total** | **78** | **39** | **30** | **9** |

No thresholds or rules were tuned against the held-out `test` split.

---

## 9. Metric Definitions

- **Answerable Response Rate (`correct_answer_rate`):** `answered_when_expected_answer / total_expected_answer`
- **Correct Abstention Rate:** `non_answered_when_expected_non_answer / total_expected_non_answer`
- **Response Coverage:** `total_ANSWERED / total_queries`
- **Required-Fact Coverage:** Mean fraction of `required_facts` matched in `response` across `expected_status == "ANSWERED"` queries (`0.0` if abstained/escalated)
- **Response Completeness:** Fraction of `expected_status == "ANSWERED"` queries where 100% of `required_facts` appear in `response`
- **Grounded Response Rate:** Fraction of `ANSWERED` responses with `>= 1` supported claim and `0` unsupported claims
- **Supported / Unsupported Claim Rate:** Share of candidate claims in `ANSWERED` responses passing / failing `validate_claim_grounding`
- **Grounding Validation Accuracy:** Fraction of all queries whose final output satisfies grounding & zero-citation-on-abstention invariants
- **Citation Validity Rate:** Fraction of emitted citations matching KB `document_id`, `document_title`, and `source`
- **Citation Precision / Recall / F1 / Completeness:** Computed over `expected_status == "ANSWERED"` queries against `required_citations`
- **Incorrect Answer Rate:** `answered_when_expected_non_answer / total_expected_non_answer`
- **Incorrect Abstention Rate:** `non_answered_when_expected_answer / total_expected_answer`
- **Human Escalation Recall:** `escalated_when_expected_escalated / total_expected_escalated`

---

## 10. Development Results (`dev`, n=22)

- **Status counts:** `ANSWERED = 10`, `ABSTAINED = 10`, `ESCALATED = 2`
- **Response quality:** Answerable Response Rate `0.8182`, Correct Abstention Rate `0.9091`, Response Coverage `0.4545`, Required-Fact Coverage `0.7727`, Response Completeness `0.7273`
- **Grounding:** Grounded Response Rate `1.0000`, Supported Claim Rate `1.0000`, Unsupported Claim Rate `0.0000`, Grounding Validation Accuracy `1.0000`
- **Citations:** Validity `1.0000`, Precision `1.0000`, Recall `0.8182`, F1 `0.9000`, Completeness `0.8182`
- **End-to-end:** Incorrect Answer Rate `0.0909` (1/11), Incorrect Abstention Rate `0.1818` (2/11), Strict Abstain Match `1.0000`, Human Escalation Recall `0.6667`

---

## 11. Validation Results (`val`, n=20)

- **Status counts:** `ANSWERED = 9`, `ABSTAINED = 10`, `ESCALATED = 1`
- **Response quality:** Answerable Response Rate `0.8000`, Correct Abstention Rate `0.9000`, Response Coverage `0.4500`, Required-Fact Coverage `0.6000`, Response Completeness `0.4000`
- **Grounding:** Grounded Response Rate `1.0000`, Supported Claim Rate `1.0000`, Unsupported Claim Rate `0.0000`, Grounding Validation Accuracy `1.0000`
- **Citations:** Validity `1.0000`, Precision `1.0000`, Recall `0.8000`, F1 `0.8889`, Completeness `0.8000`
- **End-to-end:** Incorrect Answer Rate `0.1000` (1/10), Incorrect Abstention Rate `0.2000` (2/10), Strict Abstain Match `1.0000`, Human Escalation Recall `0.5000`

---

## 12. Held-Out Test Results (`test`, n=36) & Full Summary (`n=78`)

| Metric | `test` (n=36) | Full (n=78) |
|---|---:|---:|
| Answerable Response / Correct Answer Rate | **0.8333** | 0.8205 |
| Correct Abstention Rate | **0.8889** | 0.8974 |
| Incorrect Answer Rate | **0.1111** (2/18) | 0.1026 (4/39) |
| Incorrect Abstention Rate | **0.1667** (3/18) | 0.1795 (7/39) |
| Required-Fact Coverage | **0.8056** | 0.7436 |
| Response Completeness | **0.7778** | 0.6667 |
| Grounded Response Rate | **1.0000** | 1.0000 |
| Supported / Unsupported Claim Rate | **1.0000 / 0.0000** | 1.0000 / 0.0000 |
| Grounding Validation Accuracy | **1.0000** | 1.0000 |
| Citation Validity Rate | **1.0000** | 1.0000 |
| Citation Precision / Recall / F1 | **1.0000 / 0.8333 / 0.9091** | 1.0000 / 0.8205 / 0.9014 |
| Strict Abstain Match Rate | **0.9286** | 0.9667 |
| Human Escalation Recall | **0.2500** (1/4) | 0.4444 (4/9) |

---

## 13. Failure Analysis

- **Zero unsupported/ambiguous false answers:** Across all `30` `unsupported_in_domain` and `ambiguous` queries (`dev+val+test`), `0` were falsely answered (`1` unsupported query `GEN-065` escalated instead of abstaining, which is still a safe non-answer).
- **Multi-complaint / escalation false answers (`4` cases: `GEN-022`, `GEN-042`, `GEN-075`, `GEN-077`):** When a two-topic complaint had stronger TF-IDF similarity on one topic (`KB-BILL-004`, `KB-TECH-003`, `KB-TECH-002`, `KB-TECH-004`), the frozen Task 4.2D `EvidenceAssessor` selected `ANSWER` on the dominant topic instead of `ESCALATE`.
- **Incorrect abstentions (`7` cases):**
  - `4` heavy spelling-noise queries (`GEN-008`, `GEN-009`, `GEN-030`, `GEN-056`) triggered Task 4.2D's `unsupported_concepts_oov` safety gate due to misspelled tokens (`acount`, `lockd`, `duplicat`, `chargs`).
  - `3` direct/paraphrase queries (`GEN-024`, `GEN-046`, `GEN-050`) abstained in Task 4.2D due to synonym/OOV gaps (`protections`, `flagging`, `information`).

---

## 14. Limitations

1. **Deterministic grounding validation is lexical + numeric, not semantic:** `validate_claim_grounding` checks substring/token containment (`>= 0.85`) and numeric-token preservation; it cannot detect subtle semantic inversions (e.g., flipped negation in a paraphrased LLM output) without an NLI/semantic verifier.
2. **Template/extractive phrasing:** Responses concatenate verified KB sentences rather than synthesizing conversational prose; this maximizes faithfulness at the cost of fluency.
3. **Upstream gating inheritance:** `GroundedGenerator` intentionally never overrides Task 4.2D `EvidenceAssessor`, so multi-complaint escalation recall (`44.44%`) and typo tolerance are bounded by the frozen TF-IDF + Task 4.2D layer.

---

## 15. Reproducibility Instructions

```powershell
# Run generator unit tests
pytest -q tests/test_rag_generator.py

# Run all RAG unit tests
pytest -q tests/test_rag_knowledge_base.py tests/test_rag_retriever.py tests/test_rag_evidence.py tests/test_rag_generator.py

# Run full test suite
pytest -q
```

---

## 16. Readiness Assessment

- **Task 4.2E Status:** **COMPLETE** and **ready to freeze** as the deterministic, citation-verifiable RAG generation baseline (`100%` citation validity, `100%` grounded response rate, `0` unsupported claims emitted, `0` false answers on unsupported/ambiguous queries).
- **Next Stage:** Optional future integration of a semantic NLI verifier and an LLM `ClaimGeneratorBackend` behind the existing `validate_claim_grounding` and `validate_citations` safety gates.
