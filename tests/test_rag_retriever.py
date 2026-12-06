"""Automated tests for Task 4.2B: RAG Retriever & Retrieval Evaluation."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import src.rag.evaluation as evaluation_module
from src.rag.evaluation import (
    DEFAULT_EVAL_PATH,
    DEFAULT_REPORT_PATH,
    compute_mrr,
    compute_recall_at_k,
    load_retrieval_eval,
    run_task_4_2b,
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


def test_evaluation_outputs_exist(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify frozen Task 4.2B report exists and evaluation pipeline generates valid metrics JSON."""
    assert DEFAULT_REPORT_PATH.exists()

    tmp_metrics_path = tmp_path / "retrieval_metrics.json"
    tmp_report_path = tmp_path / "task_4_2b_retriever_evaluation_report.md"
    monkeypatch.setattr(evaluation_module, "DEFAULT_METRICS_PATH", tmp_metrics_path)
    monkeypatch.setattr(evaluation_module, "DEFAULT_REPORT_PATH", tmp_report_path)

    metrics = run_task_4_2b()

    assert tmp_metrics_path.exists()
    assert tmp_report_path.exists()

    written = json.loads(tmp_metrics_path.read_text(encoding="utf-8"))
    assert written == metrics
    assert written["kb_documents"] == 18
    assert written["total_queries"] == 60
    assert written["answerable_count"] == 55
    assert written["unsupported_count"] == 5
    overall = written["overall_answerable_metrics"]
    assert {"recall@1", "recall@3", "recall@5", "mrr"}.issubset(overall.keys())
    assert overall["recall@1"] >= 0.80
    assert overall["mrr"] >= 0.85
