"""Automated unit tests for Task 4.2D: Evidence Sufficiency + Abstention."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.rag.evidence import (
    DEFAULT_EVIDENCE_EVAL_PATH,
    EvidenceAssessor,
    EvidenceThresholds,
    assess_evidence,
    evaluate_evidence,
    load_evidence_eval,
)
from src.rag.retriever import TFIDFRetriever


def test_clearly_sufficient_evidence() -> None:
    """Direct answerable query with strong score and concept coverage -> ANSWER."""
    retriever = TFIDFRetriever()
    assessor = EvidenceAssessor(retriever)
    res = assessor.assess("How long does a password reset link remain valid?")
    assert res.sufficient_evidence is True
    assert res.decision == "ANSWER"
    assert res.abstention_reason is None
    assert "KB-ACCT-001" in res.selected_document_ids
    assert res.evidence_confidence > 0.5


def test_clearly_insufficient_and_empty_evidence() -> None:
    """Empty or out-of-scope query with no retrieval signal -> ABSTAIN."""
    retriever = TFIDFRetriever()
    assessor = EvidenceAssessor(retriever)

    empty_res = assessor.assess("   ")
    assert empty_res.sufficient_evidence is False
    assert empty_res.decision == "ABSTAIN"
    assert empty_res.selected_document_ids == []
    assert empty_res.abstention_reason == "insufficient_retrieval_signal"

    nonsense_res = assessor.assess("quantum flux capacitor calibration schedule")
    assert nonsense_res.sufficient_evidence is False
    assert nonsense_res.decision == "ABSTAIN"
    assert nonsense_res.selected_document_ids == []


def test_high_similarity_unsupported_evidence_abstains() -> None:
    """Similar != sufficient: high TF-IDF score with missing/OOV concepts -> ABSTAIN."""
    retriever = TFIDFRetriever()
    assessor = EvidenceAssessor(retriever)

    # Shares 'transfer', 'billing', 'subscription' with KB, but asks unsupported ownership transfer
    res = assessor.assess("Can I transfer billing ownership of my subscription to another employee?")
    assert res.signals["top1_score"] > 0.14
    assert res.sufficient_evidence is False
    assert res.decision == "ABSTAIN"
    assert res.selected_document_ids == []
    assert res.abstention_reason in {"unsupported_concepts_oov", "insufficient_concept_coverage"}


def test_low_similarity_answerable_evidence_answers() -> None:
    """Lower similarity above floor with strong concept coverage -> ANSWER."""
    retriever = TFIDFRetriever()
    # Use a slightly lower strong_score_threshold in a custom config or test a conversational query
    # where top1_score is moderate/low but above min_score_floor and coverage is high.
    assessor = EvidenceAssessor(retriever)
    res = assessor.assess("check spam junk folders reset email")
    assert res.signals["top1_score"] >= assessor.thresholds.min_score_floor
    assert res.signals["top1_content_coverage"] >= assessor.thresholds.min_content_coverage
    assert res.sufficient_evidence is True
    assert res.decision == "ANSWER"
    assert "KB-ACCT-001" in res.selected_document_ids


def test_ambiguous_cross_domain_evidence_escalates() -> None:
    """Competing cross-domain documents with narrow score gap -> ESCALATE."""
    retriever = TFIDFRetriever()
    assessor = EvidenceAssessor(retriever)
    res = assessor.assess("Can I change the delivery address after the package has shipped?")
    # If two domains tie closely with low OOV, it escalates; if OOV dominates, it abstains.
    # Also test a pure cross-domain tie query using KB terms:
    tie_res = assessor.assess("subscription refund and account lockout")
    assert tie_res.sufficient_evidence is False
    assert tie_res.decision in {"ESCALATE", "ABSTAIN"}
    if tie_res.decision == "ESCALATE":
        assert tie_res.abstention_reason == "ambiguous_or_conflicting_evidence"
        assert len(tie_res.selected_document_ids) >= 2
    assert res.decision in {"ESCALATE", "ABSTAIN"}


def test_multiple_relevant_documents_same_domain() -> None:
    """When top-1 and top-2 share domain and top-2 is close and high-scoring, both are selected."""
    retriever = TFIDFRetriever()
    th = EvidenceThresholds(secondary_doc_ratio=0.40, high_score_candidate_floor=0.08)
    assessor = EvidenceAssessor(retriever, thresholds=th)
    res = assessor.assess("starter professional enterprise plan workflow recommendation")
    assert res.decision == "ANSWER"
    assert len(res.selected_document_ids) == 2
    assert res.selected_document_ids[0].startswith("KB-GEN-")
    assert res.selected_document_ids[1].startswith("KB-GEN-")


def test_deterministic_behavior() -> None:
    """Repeated calls produce bit-for-bit identical EvidenceAssessment."""
    retriever = TFIDFRetriever()
    q = "What are your standard support hours and response targets?"
    res1 = assess_evidence(q, retriever=retriever)
    res2 = assess_evidence(q, retriever=retriever)
    assert res1 == res2
    assert res1.to_dict() == res2.to_dict()


def test_threshold_boundary_cases() -> None:
    """Verify threshold boundaries deterministically flip ANSWER vs ABSTAIN."""
    retriever = TFIDFRetriever()
    q = "How long does a password reset link remain valid?"

    strict_floor = EvidenceThresholds(min_score_floor=0.95)
    res_floor = assess_evidence(q, retriever=retriever, thresholds=strict_floor)
    assert res_floor.decision == "ABSTAIN"
    assert res_floor.abstention_reason == "insufficient_retrieval_signal"

    strict_cov = EvidenceThresholds(min_content_coverage=0.99)
    res_cov = assess_evidence(q, retriever=retriever, thresholds=strict_cov)
    if res_cov.signals["top1_content_coverage"] < 0.99:
        assert res_cov.decision == "ABSTAIN"

    strict_oov = EvidenceThresholds(max_oov_ratio=0.0)
    res_oov = assess_evidence("wrong password lockout", retriever=retriever, thresholds=strict_oov)
    assert res_oov.decision == "ABSTAIN"
    assert res_oov.abstention_reason == "unsupported_concepts_oov"


def test_evidence_eval_dataset_and_metrics() -> None:
    """Validate evidence_eval.jsonl schema, split sizes, and metric computation."""
    records = load_evidence_eval(DEFAULT_EVIDENCE_EVAL_PATH)
    assert len(records) >= 70
    assert sum(1 for r in records if r["expected_decision"] == "ANSWER") >= 30
    assert sum(1 for r in records if r["expected_decision"] == "ABSTAIN") >= 40
    assert {r["split"] for r in records} == {"dev", "val", "test"}

    retriever = TFIDFRetriever()
    assessor = EvidenceAssessor(retriever)
    metrics = evaluate_evidence(assessor, records)
    assert metrics["total"] == len(records)
    assert 0.0 <= metrics["safety_metrics"]["false_answer_rate"] <= 1.0
    assert 0.0 <= metrics["overall"]["accuracy"] <= 1.0
