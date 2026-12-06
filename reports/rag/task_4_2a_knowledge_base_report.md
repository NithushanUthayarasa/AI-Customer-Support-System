# Task 4.2A — RAG Knowledge Base Foundation Report

## 1. Objective

Establish a clean, deterministic, auditable internal knowledge base (`data/knowledge_base/knowledge_base.jsonl`) and strict schema/validation layer (`src/rag/schemas.py`, `src/rag/knowledge_base.py`) to support downstream retrieval, citation verification, grounded response generation, and abstention.

> This knowledge base is synthetic/internal support content created for the assessment prototype and is not presented as external authoritative documentation.

---

## 2. Architecture Position

```text
Ticket Input -> Preprocessing -> Intent/Sentiment/Priority (Frozen) -> Decision Engine (Frozen)
    -> [Task 4.2A: Knowledge Base Foundation] -> (Future: Retriever -> Grounded Generation / Abstention)
```

---

## 3. KB Design

- **Format:** UTF-8 JSONL (`knowledge_base.jsonl`), one JSON object per line, sorted deterministically by `document_id`.
- **Content Policy:** Realistic, actionable internal support guidance (troubleshooting steps, eligibility windows, processing timelines, limitations, and escalation criteria) written with natural terminology without copying third-party docs or matching future evaluation queries word-for-word.

---

## 4. Schema

Required fields (`REQUIRED_KB_FIELDS`):
- `document_id` (unique, stable, pattern `^KB-(BILL|TECH|ACCT|SERV|GEN)-\d{3}$`)
- `domain` (`Billing`, `Technical`, `Account`, `Service`, `General`)
- `title`, `summary`, `content`, `keywords` (non-empty)
- `source` (`internal_support_kb`), `version` (`1.0`)
- Optional metadata: `department`, `last_updated` (`2026-12-05`)

---

## 5. Document Inventory

- `KB-ACCT-001` — Password Recovery and Self-Service Reset (`Account`)
- `KB-ACCT-002` — Account Lockout After Failed Sign-In Attempts (`Account`)
- `KB-ACCT-003` — Updating Account Email, Profile, and Security Settings (`Account`)
- `KB-BILL-001` — Duplicate or Double Subscription Charges (`Billing`)
- `KB-BILL-002` — Unrecognized or Unauthorized Card Transactions (`Billing`)
- `KB-BILL-003` — Refund Eligibility and Processing Timelines (`Billing`)
- `KB-BILL-004` — Invoices, Receipts, and Billing History Requests (`Billing`)
- `KB-GEN-001` — Product Tier Comparison and Feature Overview (`General`)
- `KB-GEN-002` — Choosing the Right Plan for Business Requirements (`General`)
- `KB-GEN-003` — Customer Support Hours, Channels, and Response Windows (`General`)
- `KB-SERV-001` — Cancelling or Terminating a Subscription (`Service`)
- `KB-SERV-002` — Upgrading, Downgrading, or Changing Service Plans (`Service`)
- `KB-SERV-003` — Hardware Order Delivery Delays and Shipment Tracking (`Service`)
- `KB-SERV-004` — Service Activation Delays and Onboarding Verification (`Service`)
- `KB-TECH-001` — Payment and Checkout Terminal Outage Recovery (`Technical`)
- `KB-TECH-002` — Application Startup Crashes and Update Rollbacks (`Technical`)
- `KB-TECH-003` — Network Connectivity and Peripheral Compatibility (`Technical`)
- `KB-TECH-004` — Data Sync Failures and Data Loss Escalation (`Technical`)

---

## 6. Domain Distribution

| Domain | Document Count |
|---|---:|
| Billing | 4 |
| Technical | 4 |
| Account | 3 |
| Service | 4 |
| General | 3 |
| **Total** | **18** |

---

## 7. Citation-ID Strategy

Every article has a single immutable `document_id` (e.g., `[KB-BILL-001]`) resolvable via `get_document_by_id(docs, document_id)` so future RAG responses can emit verifiable inline citations.

---

## 8. Validation Results

`validate_knowledge_base(load_knowledge_base())`: **PASS** (`valid=True`, `total_documents=18`, `deterministic_id_order=True`, 0 duplicate IDs, 0 duplicate documents, all 5 domains covered).

---

## 9. Test Results

- `pytest -q tests/test_rag_knowledge_base.py`: **8 passed in 0.06s**
- `pytest -q` (full suite): **109 passed in 31.48s**

---

## 10. Security / PII Checks

- Zero customer names, emails, phone numbers, ticket IDs, API keys, secrets, or external URLs.

---

## 11. Reproducibility

- Static UTF-8 JSONL with deterministic ID ordering; repeated `load_knowledge_base()` and `validate_knowledge_base()` calls produce identical outputs.

---

## 12. Design Assumptions

- 18 focused, high-signal articles (3–4 per domain) provide sufficient coverage for initial retrieval benchmarking and abstention testing.

---

## 13. Limitations

- Synthetic internal prototype content; does not cover every edge-case product SKU or regional tax policy.

---

## 14. Scope Confirmation

**Retrieval, embeddings, vector databases, and LLM response generation are intentionally NOT implemented in Task 4.2A.**

---

## 15. Next Planned RAG Stage

**Task 4.2B — Retriever Implementation & Retrieval Evaluation (Recall@K / MRR).**
