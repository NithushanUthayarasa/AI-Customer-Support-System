"""Automated tests for Task 4.2E: Grounded Response Generation & Verifiable Citations."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.rag.evidence import EvidenceAssessment, EvidenceAssessor
from src.rag.generator import (
    DEFAULT_GENERATION_EVAL_PATH,
    GroundedGenerator,
    evaluate_generation,
    load_generation_eval,
    validate_claim_grounding,
    validate_citations,
)
from src.rag.retriever import TFIDFRetriever


def _make_assessment(
    decision: str = "ANSWER",
    sufficient: bool = True,
    selected_ids: list[str] | None = None,
    confidence: float = 0.85,
    abstention_reason: str | None = None,
) -> EvidenceAssessment:
    return EvidenceAssessment(
        sufficient_evidence=sufficient,
        evidence_confidence=confidence,
        selected_document_ids=selected_ids if selected_ids is not None else [],
        evidence_reason="test assessment",
        abstention_reason=abstention_reason,
        decision=decision,
        signals={},
    )


def test_01_correct_grounded_answer_generation() -> None:
    """1. Correct grounded answer generation from real retriever + evidence assessment."""
    retriever = TFIDFRetriever()
    assessor = EvidenceAssessor(retriever)
    generator = GroundedGenerator()

    q = "How long does a password reset link remain valid?"
    retrieved = retriever.retrieve(q, top_k=5)
    assessment = assessor.assess(q)
    res = generator.generate(q, retrieved, assessment)

    assert res.status == "ANSWERED"
    assert "30 minutes" in res.response
    assert len(res.supported_claims) >= 1
    assert res.unsupported_claims == []
    assert res.abstention_reason is None
    assert res.grounding_confidence > 0.5


def test_02_citation_correctness() -> None:
    """2. Citations contain valid document_id, document_title, and source matching KB."""
    retriever = TFIDFRetriever()
    assessor = EvidenceAssessor(retriever)
    generator = GroundedGenerator()

    q = "What are your standard support hours in UTC?"
    res = generator.generate(q, retriever.retrieve(q, top_k=5), assessor.assess(q))

    assert res.status == "ANSWERED"
    assert len(res.citations) >= 1
    for cit in res.citations:
        assert set(cit.keys()) == {"document_id", "document_title", "source"}
        kb_doc = generator.kb_by_id[cit["document_id"]]
        assert cit["document_title"] == kb_doc.title
        assert cit["source"] == kb_doc.source
        assert cit["document_id"] in res.used_document_ids


def test_03_invalid_citation_rejection() -> None:
    """3. Invalid, fabricated, or unretrieved citations are rejected by validate_citations."""
    generator = GroundedGenerator()
    valid, rejected = validate_citations(
        candidate_doc_ids=["KB-ACCT-001", "KB-FAKE-999", "KB-BILL-001"],
        retrieved_doc_ids={"KB-ACCT-001"},
        allowed_doc_ids={"KB-ACCT-001"},
        kb_by_id=generator.kb_by_id,
    )
    assert [c.document_id for c in valid] == ["KB-ACCT-001"]
    assert rejected == ["KB-FAKE-999", "KB-BILL-001"]


def test_04_multiple_document_citations() -> None:
    """4. Multi-document evidence selection produces multiple verifiable citations."""
    generator = GroundedGenerator()
    retrieved = [
        {"document_id": "KB-GEN-001", "score": 0.25},
        {"document_id": "KB-GEN-002", "score": 0.22},
    ]
    assessment = _make_assessment(
        decision="ANSWER",
        sufficient=True,
        selected_ids=["KB-GEN-001", "KB-GEN-002"],
    )
    res = generator.generate("Which product tier should our team choose?", retrieved, assessment)

    assert res.status == "ANSWERED"
    assert set(res.used_document_ids) == {"KB-GEN-001", "KB-GEN-002"}
    assert {c["document_id"] for c in res.citations} == {"KB-GEN-001", "KB-GEN-002"}


def test_05_unsupported_factual_statement_prevention() -> None:
    """5. Unsupported or fabricated claims are rejected and removed; all-unsupported -> ABSTAINED."""
    generator = GroundedGenerator()
    retrieved = [{"document_id": "KB-ACCT-001", "score": 0.30}]
    assessment = _make_assessment(decision="ANSWER", sufficient=True, selected_ids=["KB-ACCT-001"])

    mixed_claims = [
        ("A one-time reset link is sent within 5 minutes and remains valid for 30 minutes.", "KB-ACCT-001"),
        ("Support agents will also issue a $50 account credit automatically.", "KB-ACCT-001"),
    ]
    res = generator.generate("reset link", retrieved, assessment, candidate_claims=mixed_claims)
    assert res.status == "ANSWERED"
    assert len(res.supported_claims) == 1
    assert len(res.unsupported_claims) == 1
    assert "$50 account credit" not in res.response

    # If all claims are unsupported, generator must abstain rather than answer.
    all_bad = [("We offer 99.999% uptime refunds via Bitcoin.", "KB-ACCT-001")]
    res_bad = generator.generate("reset link", retrieved, assessment, candidate_claims=all_bad)
    assert res_bad.status == "ABSTAINED"
    assert res_bad.citations == []
    assert res_bad.abstention_reason == "grounding_validation_failed"


def test_06_abstention_when_evidence_insufficient() -> None:
    """6. ABSTAIN assessment produces ABSTAINED result with no citations."""
    retriever = TFIDFRetriever()
    assessor = EvidenceAssessor(retriever)
    generator = GroundedGenerator()

    q = "Do you offer a 50 percent non-profit discount on Enterprise annual plans?"
    res = generator.generate(q, retriever.retrieve(q, top_k=5), assessor.assess(q))

    assert res.status == "ABSTAINED"
    assert res.citations == []
    assert res.used_document_ids == []
    assert res.grounding_confidence == 0.0
    assert res.abstention_reason is not None


def test_07_escalation_when_evidence_escalates() -> None:
    """7. ESCALATE assessment produces ESCALATED response mentioning specialist review."""
    generator = GroundedGenerator()
    assessment = _make_assessment(
        decision="ESCALATE",
        sufficient=False,
        selected_ids=["KB-BILL-001", "KB-ACCT-002"],
        abstention_reason="ambiguous_or_conflicting_evidence",
    )
    res = generator.generate("refund and lockout", [{"document_id": "KB-BILL-001"}], assessment)

    assert res.status == "ESCALATED"
    assert res.citations == []
    assert res.used_document_ids == []
    assert "escalation" in res.response.lower() or "specialist" in res.response.lower()


def test_08_empty_retrieval_results() -> None:
    """8. Empty retrieved_documents forces safe abstention even if assessment says ANSWER."""
    generator = GroundedGenerator()
    assessment = _make_assessment(decision="ANSWER", sufficient=True, selected_ids=["KB-ACCT-001"])
    res = generator.generate("password reset", [], assessment)

    assert res.status == "ABSTAINED"
    assert res.citations == []
    assert res.abstention_reason == "empty_retrieved_documents"


def test_09_irrelevant_retrieved_documents_rejected() -> None:
    """9. Retrieved documents that do not match selected_document_ids are never cited."""
    generator = GroundedGenerator()
    retrieved = [{"document_id": "KB-TECH-001", "score": 0.12}]
    assessment = _make_assessment(decision="ANSWER", sufficient=True, selected_ids=["KB-ACCT-001"])
    res = generator.generate("password reset", retrieved, assessment)

    assert res.status == "ABSTAINED"
    assert res.citations == []
    assert res.abstention_reason == "no_valid_selected_documents"


def test_10_multi_complaint_response_handling() -> None:
    """10. Cross-domain multi-complaint queries safely escalate or abstain without fabricating."""
    retriever = TFIDFRetriever()
    assessor = EvidenceAssessor(retriever)
    generator = GroundedGenerator()

    q = "My account is locked out and I also see an unrecognized card charge on my statement."
    res = generator.generate(q, retriever.retrieve(q, top_k=5), assessor.assess(q))

    assert res.status in {"ESCALATED", "ABSTAINED"}
    assert res.citations == []


def test_11_deterministic_repeated_output() -> None:
    """11. Repeated generation calls produce identical outputs."""
    retriever = TFIDFRetriever()
    assessor = EvidenceAssessor(retriever)
    generator = GroundedGenerator()

    q = "How many months of past invoices can I download?"
    retrieved = retriever.retrieve(q, top_k=5)
    assessment = assessor.assess(q)
    r1 = generator.generate(q, retrieved, assessment)
    r2 = generator.generate(q, retrieved, assessment)

    assert r1 == r2
    assert r1.to_dict() == r2.to_dict()


def test_12_no_fabricated_document_ids() -> None:
    """12. Fabricated document IDs in assessment or claims are never accepted."""
    generator = GroundedGenerator()
    assert not validate_claim_grounding(
        "Reset links expire in 30 minutes.",
        "KB-NONEXISTENT-001",
        generator.kb_by_id,
        {"KB-NONEXISTENT-001"},
    )
    assessment = _make_assessment(decision="ANSWER", sufficient=True, selected_ids=["KB-NONEXISTENT-001"])
    res = generator.generate("reset", [{"document_id": "KB-NONEXISTENT-001"}], assessment)
    assert res.status == "ABSTAINED"
    assert res.citations == []


def test_13_no_citations_on_abstention_responses() -> None:
    """13. Abstention responses always return empty citations and empty used_document_ids."""
    generator = GroundedGenerator()
    assessment = _make_assessment(
        decision="ABSTAIN",
        sufficient=False,
        selected_ids=["KB-ACCT-001"],
        abstention_reason="insufficient_concept_coverage",
    )
    res = generator.generate("random unsupported query", [{"document_id": "KB-ACCT-001"}], assessment)
    assert res.status == "ABSTAINED"
    assert res.citations == []
    assert res.used_document_ids == []


def test_14_missing_or_malformed_input_handling() -> None:
    """14. Missing assessment, empty query, or malformed retrieved entries handled safely."""
    generator = GroundedGenerator()
    r_none = generator.generate("password reset", [{"document_id": "KB-ACCT-001"}], None)
    assert r_none.status == "ABSTAINED"
    assert r_none.abstention_reason == "missing_or_invalid_evidence_assessment"

    r_empty_q = generator.generate("   ", [{"document_id": "KB-ACCT-001"}], _make_assessment(selected_ids=["KB-ACCT-001"]))
    assert r_empty_q.status == "ABSTAINED"
    assert r_empty_q.abstention_reason == "empty_query"

    r_malformed = generator.generate("password reset", [{"bad_key": "KB-ACCT-001"}], _make_assessment(selected_ids=["KB-ACCT-001"]))
    assert r_malformed.status == "ABSTAINED"
    assert r_malformed.abstention_reason == "empty_retrieved_documents"


def test_15_generation_eval_dataset_and_pipeline() -> None:
    """Verify generation_eval.jsonl loads and end-to-end evaluation computes valid metrics."""
    records = load_generation_eval(DEFAULT_GENERATION_EVAL_PATH)
    assert len(records) >= 70
    assert {r["split"] for r in records} == {"dev", "val", "test"}

    retriever = TFIDFRetriever()
    assessor = EvidenceAssessor(retriever)
    generator = GroundedGenerator()
    metrics = evaluate_generation(retriever, assessor, generator, records[:15])
    assert metrics["grounding"]["grounding_validation_accuracy"] == 1.0
    assert metrics["citations"]["citation_validity_rate"] == 1.0
