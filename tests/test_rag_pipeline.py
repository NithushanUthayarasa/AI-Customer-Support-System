"""End-to-end integration tests for Task 4.2F: RAGPipeline."""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.rag import RAGPipeline, RAGPipelineResult
from src.rag.evidence import EvidenceAssessment
from src.rag.generator import GenerationResult, GroundedGenerator


def test_01_direct_billing_question() -> None:
    """1. Direct billing question -> relevant article, grounded answer, valid citation."""
    pipeline = RAGPipeline()
    res = pipeline.resolve("How long does a refund take for a duplicate subscription charge?")

    assert isinstance(res, RAGPipelineResult)
    assert res.evidence_decision == "ANSWER"
    assert res.status == "ANSWERED"
    assert "KB-BILL-001" in res.used_document_ids
    assert any(c["document_id"] == "KB-BILL-001" for c in res.citations)
    assert "duplicate" in res.response.lower()
    assert "3 to 5 business days" in res.response
    assert res.unsupported_claims == []
    assert res.latency_ms >= 0.0


def test_02_technical_payment_terminal_failure() -> None:
    """2. Technical payment-terminal failure -> relevant technical evidence and grounded guidance."""
    pipeline = RAGPipeline()
    res = pipeline.resolve("Our POS checkout terminal stopped processing card payments, what should we check?")

    assert res.status == "ANSWERED"
    assert "KB-TECH-001" in res.used_document_ids
    assert any(c["document_id"] == "KB-TECH-001" for c in res.citations)
    assert "0.01" in res.response or "power" in res.response.lower()


def test_03_unsupported_in_domain_question() -> None:
    """3. Unsupported in-domain question -> safe abstention with zero citations."""
    pipeline = RAGPipeline()
    res = pipeline.resolve("Can I transfer billing ownership of my subscription to another employee?")

    assert res.evidence_decision == "ABSTAIN"
    assert res.status == "ABSTAINED"
    assert res.citations == []
    assert res.used_document_ids == []
    assert res.abstention_reason is not None


def test_04_ambiguous_question() -> None:
    """4. Ambiguous question -> abstention or escalation according to evidence assessment."""
    pipeline = RAGPipeline()
    res = pipeline.resolve("It is broken, please fix it.")

    assert res.evidence_decision in {"ABSTAIN", "ESCALATE"}
    assert res.status in {"ABSTAINED", "ESCALATED"}
    assert res.citations == []
    assert res.used_document_ids == []


def test_05_multi_complaint_question() -> None:
    """5. Multi-complaint question -> escalates or safely abstains without fabricating."""
    pipeline = RAGPipeline()
    res = pipeline.resolve(
        "My account is locked out and I also see an unrecognized card charge on my statement."
    )

    assert res.status in {"ESCALATED", "ABSTAINED"}
    assert res.citations == []
    assert res.used_document_ids == []


def test_06_empty_query() -> None:
    """6. Empty query -> safe input validation abstention without hitting retriever."""
    pipeline = RAGPipeline()
    res = pipeline.resolve("")

    assert res.status == "ABSTAINED"
    assert res.evidence_decision == "ABSTAIN"
    assert res.retrieved_documents == []
    assert res.citations == []
    assert res.abstention_reason == "invalid_or_empty_query"


def test_07_whitespace_only_query() -> None:
    """7. Whitespace-only query -> safe input validation abstention."""
    pipeline = RAGPipeline()
    res = pipeline.resolve("   \t\n  ")

    assert res.status == "ABSTAINED"
    assert res.evidence_decision == "ABSTAIN"
    assert res.retrieved_documents == []
    assert res.citations == []
    assert res.abstention_reason == "invalid_or_empty_query"


def test_08_retrieved_article_not_selected_cannot_be_cited() -> None:
    """8. Retrieved article not selected by evidence assessment cannot be cited."""
    mock_retriever = MagicMock()
    mock_retriever.retrieve.return_value = [
        {"document_id": "KB-ACCT-001", "title": "Password Recovery", "domain": "Account", "score": 0.30},
        {"document_id": "KB-BILL-001", "title": "Duplicate Charges", "domain": "Billing", "score": 0.12},
    ]
    mock_assessor = MagicMock()
    mock_assessor.assess.return_value = EvidenceAssessment(
        sufficient_evidence=True,
        evidence_confidence=0.85,
        selected_document_ids=["KB-ACCT-001"],
        evidence_reason="selected KB-ACCT-001 only",
        abstention_reason=None,
        decision="ANSWER",
        signals={},
    )
    mock_generator = MagicMock(spec=GroundedGenerator)
    mock_generator.kb_by_id = GroundedGenerator().kb_by_id
    mock_generator.generate.return_value = GenerationResult(
        status="ANSWERED",
        response="Reset link valid for 30 minutes.",
        citations=[
            {"document_id": "KB-ACCT-001", "document_title": "Password Recovery and Self-Service Reset", "source": "internal_support_kb"},
            {"document_id": "KB-BILL-001", "document_title": "Duplicate or Double Subscription Charges", "source": "internal_support_kb"},
        ],
        used_document_ids=["KB-ACCT-001", "KB-BILL-001"],
        grounding_confidence=0.85,
        supported_claims=[{"claim": "Reset link valid for 30 minutes.", "document_id": "KB-ACCT-001"}],
        unsupported_claims=[],
        abstention_reason=None,
    )

    pipeline = RAGPipeline(retriever=mock_retriever, assessor=mock_assessor, generator=mock_generator)
    res = pipeline.resolve("password reset link")

    assert res.status == "ANSWERED"
    assert res.used_document_ids == ["KB-ACCT-001"]
    assert [c["document_id"] for c in res.citations] == ["KB-ACCT-001"]


def test_09_nonexistent_citation_rejected() -> None:
    """9. Nonexistent citation/document ID from generator is rejected by pipeline gate."""
    mock_retriever = MagicMock()
    mock_retriever.retrieve.return_value = [
        {"document_id": "KB-ACCT-001", "title": "Password Recovery", "domain": "Account", "score": 0.30},
    ]
    mock_assessor = MagicMock()
    mock_assessor.assess.return_value = EvidenceAssessment(
        sufficient_evidence=True,
        evidence_confidence=0.85,
        selected_document_ids=["KB-ACCT-001"],
        evidence_reason="selected KB-ACCT-001",
        abstention_reason=None,
        decision="ANSWER",
        signals={},
    )
    mock_generator = MagicMock(spec=GroundedGenerator)
    mock_generator.kb_by_id = GroundedGenerator().kb_by_id
    mock_generator.generate.return_value = GenerationResult(
        status="ANSWERED",
        response="Fake answer.",
        citations=[{"document_id": "KB-FAKE-404", "document_title": "Fake", "source": "fake"}],
        used_document_ids=["KB-FAKE-404"],
        grounding_confidence=0.90,
        supported_claims=[],
        unsupported_claims=[],
        abstention_reason=None,
    )

    pipeline = RAGPipeline(retriever=mock_retriever, assessor=mock_assessor, generator=mock_generator)
    res = pipeline.resolve("password reset")

    assert res.status == "ABSTAINED"
    assert res.citations == []
    assert res.used_document_ids == []
    assert res.abstention_reason == "pipeline_citation_validation_failed"


def test_10_insufficient_evidence_no_fabricated_answer_or_citation() -> None:
    """10. When assessor returns ABSTAIN, pipeline blocks any fabricated ANSWER from generator."""
    mock_retriever = MagicMock()
    mock_retriever.retrieve.return_value = [
        {"document_id": "KB-ACCT-001", "title": "Password Recovery", "domain": "Account", "score": 0.15},
    ]
    mock_assessor = MagicMock()
    mock_assessor.assess.return_value = EvidenceAssessment(
        sufficient_evidence=False,
        evidence_confidence=0.20,
        selected_document_ids=[],
        evidence_reason="insufficient",
        abstention_reason="insufficient_concept_coverage",
        decision="ABSTAIN",
        signals={},
    )
    mock_generator = MagicMock(spec=GroundedGenerator)
    mock_generator.kb_by_id = GroundedGenerator().kb_by_id
    mock_generator.generate.return_value = GenerationResult(
        status="ANSWERED",
        response="Fabricated answer",
        citations=[{"document_id": "KB-ACCT-001", "document_title": "x", "source": "y"}],
        used_document_ids=["KB-ACCT-001"],
        grounding_confidence=0.9,
        supported_claims=[],
        unsupported_claims=[],
        abstention_reason=None,
    )

    pipeline = RAGPipeline(retriever=mock_retriever, assessor=mock_assessor, generator=mock_generator)
    res = pipeline.resolve("unsupported query")

    assert res.status == "ABSTAINED"
    assert res.citations == []
    assert res.used_document_ids == []


def test_11_deterministic_and_invalid_type_handling() -> None:
    """11. Repeated calls are deterministic (excluding latency_ms) and None input is safe."""
    pipeline = RAGPipeline()
    r1 = pipeline.resolve("What are your standard support hours in UTC?").to_dict()
    r2 = pipeline.resolve("What are your standard support hours in UTC?").to_dict()
    r1.pop("latency_ms")
    r2.pop("latency_ms")
    assert r1 == r2

    r_none = pipeline.resolve(None)
    assert r_none.status == "ABSTAINED"
    assert r_none.abstention_reason == "invalid_or_empty_query"
