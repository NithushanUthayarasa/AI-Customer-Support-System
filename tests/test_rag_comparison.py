"""Automated tests for Task 4.2H: TF-IDF vs Semantic Comparative Evaluation."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.rag.comparison import compute_paired_stats, evaluate_single_retriever
from src.rag.evaluation import load_retrieval_eval
from src.rag.retriever import TFIDFRetriever
from src.rag.schemas import VALID_KB_DOMAINS
from src.rag.semantic_retriever import SemanticRetriever


class _SpyRetriever:
    """Wrapper recording exact queries passed to an underlying retriever."""

    def __init__(self, inner: TFIDFRetriever) -> None:
        self.inner = inner
        self.documents = inner.documents
        self.seen_queries: list[str] = []

    def retrieve(self, query: str, top_k: int = 5):
        self.seen_queries.append(query)
        return self.inner.retrieve(query, top_k=top_k)


def test_01_identical_queries_kb_and_unchanged_labels() -> None:
    """1-3 & 9. Identical queries/KB passed to both retrievers; frozen TF-IDF metrics unchanged."""
    eval_records = load_retrieval_eval()
    assert len(eval_records) == 60
    assert sum(1 for r in eval_records if r["answerable"]) == 55
    assert sum(1 for r in eval_records if not r["answerable"]) == 5

    tfidf = TFIDFRetriever()
    spy_a = _SpyRetriever(tfidf)
    spy_b = _SpyRetriever(tfidf)

    res_a = evaluate_single_retriever(spy_a, eval_records, repetitions=1)
    res_b = evaluate_single_retriever(spy_b, eval_records, repetitions=1)

    assert spy_a.seen_queries == spy_b.seen_queries
    assert res_a["kb_documents"] == 18
    assert res_a["answerable_count"] == 55
    assert res_a["unsupported_count"] == 5

    # Verify frozen Task 4.2B baseline numbers are completely unchanged
    ov = res_a["overall_answerable"]
    assert ov["recall@1"] == 0.8545
    assert ov["recall@3"] == 0.9636
    assert ov["recall@5"] == 0.9636
    assert ov["mrr"] == 0.9060


def test_02_unsupported_excluded_from_answerable_recall_and_mrr_math() -> None:
    """4-7. Verify Recall@K, MRR, unsupported exclusion, and per-domain aggregation."""

    class _MockRetriever:
        def __init__(self) -> None:
            self.documents = TFIDFRetriever().documents

        def retrieve(self, query: str, top_k: int = 5):
            if "q1" in query:
                order = ["KB-BILL-001", "KB-ACCT-001", "KB-TECH-001", "KB-SERV-001", "KB-GEN-001"]
            elif "q2" in query:
                order = ["KB-GEN-001", "KB-ACCT-001", "KB-BILL-001", "KB-TECH-001", "KB-SERV-001"]
            else:
                order = ["KB-SERV-001", "KB-BILL-001", "KB-ACCT-001", "KB-TECH-001", "KB-GEN-001"]
            return [
                {"document_id": doc_id, "title": doc_id, "domain": "Billing", "score": round(0.5 - 0.1 * i, 4)}
                for i, doc_id in enumerate(order[:top_k])
            ]

    records = [
        {
            "query_id": "T1",
            "query": "q1 billing",
            "query_type": "direct",
            "domain": "Billing",
            "answerable": True,
            "relevant_document_ids": ["KB-BILL-001"],
        },
        {
            "query_id": "T2",
            "query": "q2 account",
            "query_type": "direct",
            "domain": "Account",
            "answerable": True,
            "relevant_document_ids": ["KB-ACCT-001"],  # rank 2 -> RR = 0.5
        },
        {
            "query_id": "T3",
            "query": "q3 unsupported",
            "query_type": "in_domain_unsupported",
            "domain": "Service",
            "answerable": False,
            "relevant_document_ids": [],
        },
    ]

    out = evaluate_single_retriever(_MockRetriever(), records, repetitions=1)
    assert out["answerable_count"] == 2
    assert out["unsupported_count"] == 1
    assert out["overall_answerable"]["recall@1"] == 0.5
    assert out["overall_answerable"]["recall@3"] == 1.0
    assert out["overall_answerable"]["mrr"] == 0.75
    assert out["per_domain"]["Billing"]["recall@1"] == 1.0
    assert out["per_domain"]["Account"]["recall@1"] == 0.0
    assert out["per_domain"]["Account"]["mrr"] == 0.5
    assert out["per_domain"]["Service"]["count"] == 0  # unsupported excluded
    assert set(out["per_domain"].keys()) == set(VALID_KB_DOMAINS)
    assert out["unsupported"]["positive_score_count"] == 1


def test_03_determinism_and_paired_stats() -> None:
    """8. Evaluation metrics & paired bootstrap CIs are deterministic (excluding latency)."""
    eval_records = load_retrieval_eval()[:20]
    tfidf = TFIDFRetriever()

    r1 = evaluate_single_retriever(tfidf, eval_records, repetitions=1)
    r2 = evaluate_single_retriever(tfidf, eval_records, repetitions=1)
    assert r1["overall_answerable"] == r2["overall_answerable"]
    assert r1["per_domain"] == r2["per_domain"]
    assert r1["answerable_details"] == r2["answerable_details"]

    # Mock semantic rows beating TF-IDF on 1 row
    sem_rows = [dict(x) for x in r1["answerable_details"]]
    sem_rows[0]["recall@1"] = 1.0
    sem_rows[0]["mrr"] = 1.0
    stats1 = compute_paired_stats(r1["answerable_details"], sem_rows, n_bootstrap=200, seed=42)
    stats2 = compute_paired_stats(r1["answerable_details"], sem_rows, n_bootstrap=200, seed=42)
    assert stats1 == stats2
    assert stats1["n_paired_queries"] == len(sem_rows)
