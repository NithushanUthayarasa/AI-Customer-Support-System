"""Automated tests for Task 4.2B: RAG Retriever & Retrieval Evaluation."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.rag.evaluation import (
    DEFAULT_EVAL_PATH,
    DEFAULT_METRICS_PATH,
    DEFAULT_REPORT_PATH,
    compute_mrr,
    compute_recall_at_k,
    load_retrieval_eval,
)
from src.rag.retriever import TFIDFRetriever


def test_retriever_initializes_and_respects_top_k() -> None:
    """Tests 1-5: KB loads, retriever initializes, returns required fields, respects top_k."""
    retriever = TFIDFRetriever()
    assert len(retriever.documents) == 18

    for k in [1, 3, 5]:
        res = retriever.retrieve("duplicate subscription charge", top_k=k)
        assert len(res) == k
        for item in res:
            assert {"document_id", "title", "domain", "score"}.issubset(set(item.keys()))
            assert isinstance(item["score"], float)


def test_scores_descending_and_deterministic_ties() -> None:
    """Tests 7-10: Scores ordered descending, deterministic tie-breaking, safe empty query."""
    retriever = TFIDFRetriever()
    res1 = retriever.retrieve("password reset", top_k=5)
    res2 = retriever.retrieve("password reset", top_k=5)
    assert res1 == res2
    scores = [r["score"] for r in res1]
    assert scores == sorted(scores, reverse=True)

    # Empty query produces deterministic document_id ascending order with 0.0 scores
    empty_res = retriever.retrieve("   ", top_k=5)
    assert len(empty_res) == 5
    assert all(r["score"] == 0.0 for r in empty_res)
    assert [r["document_id"] for r in empty_res] == sorted([r["document_id"] for r in empty_res])


def test_eval_dataset_schema_and_mix() -> None:
    """Tests 11-13: Evaluation ground-truth validates, includes multi-doc and unsupported."""
    records = load_retrieval_eval(DEFAULT_EVAL_PATH)
    assert len(records) >= 60
    assert any(len(r["relevant_document_ids"]) > 1 for r in records if r["answerable"])
    assert any(not r["answerable"] and r["relevant_document_ids"] == [] for r in records)


def test_recall_mrr_and_positive_evidence_math() -> None:
    """Tests 14-16: Recall@K, MRR, and Positive-Evidence Recall@K math."""
    mock_ranked = [
        {"document_id": "KB-GEN-001", "score": 0.25},
        {"document_id": "KB-BILL-001", "score": 0.0},
        {"document_id": "KB-ACCT-001", "score": 0.0},
    ]
    rel = {"KB-BILL-001"}
    assert compute_recall_at_k(mock_ranked, rel, k=1, require_positive_score=False) == 0.0
    assert compute_recall_at_k(mock_ranked, rel, k=3, require_positive_score=False) == 1.0
    assert compute_recall_at_k(mock_ranked, rel, k=3, require_positive_score=True) == 0.0
    assert compute_mrr(mock_ranked, rel) == 0.5


def test_evaluation_outputs_exist() -> None:
    """Verify metrics JSON and Task 4.2B report exist."""
    assert DEFAULT_METRICS_PATH.exists()
    assert DEFAULT_REPORT_PATH.exists()
