"""Grounded response generation and verifiable citation layer (Task 4.2E).

Consumes:
    - Customer query
    - Retrieved knowledge-base documents (from frozen Task 4.2B TFIDFRetriever)
    - EvidenceAssessment (from frozen Task 4.2D EvidenceAssessor)

Produces a strictly evidence-gated, citation-verified GenerationResult without
modifying any frozen Task 4.2A-4.2D components or requiring external LLM APIs.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Protocol

from src.rag.evidence import EvidenceAssessment, extract_content_tokens
from src.rag.knowledge_base import DEFAULT_KB_PATH, load_knowledge_base
from src.rag.retriever import normalize_query
from src.rag.schemas import KBDocument

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_GENERATION_EVAL_PATH = PROJECT_ROOT / "data" / "knowledge_base" / "generation_eval.jsonl"

VALID_STATUSES: frozenset[str] = frozenset({"ANSWERED", "ABSTAINED", "ESCALATED"})


@dataclass(frozen=True)
class Citation:
    """Verifiable citation traceable to an actual KB document."""

    document_id: str
    document_title: str
    source: str

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


@dataclass(frozen=True)
class GenerationResult:
    """Structured output of the grounded response generation layer."""

    status: str  # "ANSWERED" | "ABSTAINED" | "ESCALATED"
    response: str
    citations: list[dict[str, str]]
    used_document_ids: list[str]
    grounding_confidence: float
    supported_claims: list[dict[str, str]]
    unsupported_claims: list[str]
    abstention_reason: str | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ClaimGeneratorBackend(Protocol):
    """Protocol for pluggable claim-extraction / response-generation backends."""

    def extract_claims(
        self,
        query: str,
        selected_docs: list[KBDocument],
    ) -> list[tuple[str, str]]:
        """Return ordered list of (statement_text, document_id) pairs."""
        ...


def split_sentences(text: str) -> list[str]:
    """Deterministically split KB article text into non-empty sentences."""
    cleaned = re.sub(r"\s+", " ", str(text or "")).strip()
    if not cleaned:
        return []
    parts = re.split(r"(?<=[.!?])\s+", cleaned)
    return [p.strip() for p in parts if p.strip()]


class ExtractiveClaimBackend:
    """Deterministic extractive backend over selected KB documents (zero external APIs)."""

    def __init__(self, max_sentences_per_doc: int = 4) -> None:
        self.max_sentences_per_doc = max_sentences_per_doc

    def extract_claims(
        self,
        query: str,
        selected_docs: list[KBDocument],
    ) -> list[tuple[str, str]]:
        q_tokens = set(extract_content_tokens(query))
        claims: list[tuple[str, str]] = []

        for doc in selected_docs:
            sentences = split_sentences(doc.content)
            if not sentences:
                continue

            scored: list[tuple[int, float, str]] = []
            for idx, sent in enumerate(sentences):
                s_tokens = set(extract_content_tokens(sent))
                overlap = len(q_tokens & s_tokens) if q_tokens else 0
                is_warning_or_escalation = bool(
                    re.search(r"\b(limitations?|escalate|do not|cannot|not guaranteed)\b", sent.lower())
                )
                # Keep sentences that directly overlap the query or carry critical warnings/escalations.
                score = float(overlap) + (0.5 if is_warning_or_escalation else 0.0)
                scored.append((idx, score, sent))

            # Select sentences with positive relevance, preserving original document order.
            selected_indices = {
                idx for idx, score, _ in scored if score >= 1.0 or (score > 0.0 and len(sentences) <= 4)
            }
            if not selected_indices:
                # Fallback: pick top-scoring sentences (or first 2) if query used synonyms.
                ranked = sorted(scored, key=lambda x: (-x[1], x[0]))
                selected_indices = {idx for idx, _, _ in ranked[: min(2, len(ranked))]}

            chosen = [
                (sent, doc.document_id)
                for idx, _, sent in scored
                if idx in selected_indices
            ][: self.max_sentences_per_doc]
            claims.extend(chosen)

        return claims


def validate_citations(
    candidate_doc_ids: list[str],
    retrieved_doc_ids: set[str],
    allowed_doc_ids: set[str],
    kb_by_id: dict[str, KBDocument],
) -> tuple[list[Citation], list[str]]:
    """Validate candidate citations against retrieved docs, selected evidence, and KB.

    Returns:
        (valid_citations, rejected_doc_ids)
    """
    valid: list[Citation] = []
    rejected: list[str] = []
    seen: set[str] = set()

    for doc_id in candidate_doc_ids:
        if doc_id in seen:
            continue
        seen.add(doc_id)
        doc = kb_by_id.get(doc_id)
        if doc is None or doc_id not in retrieved_doc_ids or doc_id not in allowed_doc_ids:
            rejected.append(doc_id)
            continue
        valid.append(
            Citation(
                document_id=doc.document_id,
                document_title=doc.title,
                source=doc.source,
            )
        )
    return valid, rejected


def validate_claim_grounding(
    claim_text: str,
    doc_id: str,
    kb_by_id: dict[str, KBDocument],
    allowed_doc_ids: set[str],
) -> bool:
    """Verify whether a single factual claim is supported by its attributed KB document.

    Limitations:
        Deterministic lexical/numeric verification checks substring containment,
        content-token containment (>= 85%), and numeric-token preservation; it does
        not perform deep semantic entailment.
    """
    if doc_id not in allowed_doc_ids or doc_id not in kb_by_id:
        return False

    doc = kb_by_id[doc_id]
    norm_claim = normalize_query(claim_text)
    if not norm_claim:
        return False

    doc_source_text = normalize_query(f"{doc.summary} {doc.content}")
    if norm_claim in doc_source_text:
        return True

    claim_tokens = extract_content_tokens(claim_text)
    if not claim_tokens:
        return False

    doc_tokens = set(extract_content_tokens(doc_source_text))
    contained = sum(1 for tok in claim_tokens if tok in doc_tokens)
    token_ratio = contained / len(claim_tokens)

    # Every numeric token (timelines, counts, prices, percentages) in the claim must exist in the doc.
    claim_numbers = set(re.findall(r"\b\d+(?:\.\d+)?\b", norm_claim))
    doc_numbers = set(re.findall(r"\b\d+(?:\.\d+)?\b", doc_source_text))
    if not claim_numbers.issubset(doc_numbers):
        return False

    return token_ratio >= 0.85


class GroundedGenerator:
    """Evidence-gated, citation-verified grounded response generator."""

    def __init__(
        self,
        kb_path: Path = DEFAULT_KB_PATH,
        backend: ClaimGeneratorBackend | None = None,
    ) -> None:
        self.kb_path = Path(kb_path)
        self.documents: list[KBDocument] = load_knowledge_base(self.kb_path)
        self.kb_by_id: dict[str, KBDocument] = {d.document_id: d for d in self.documents}
        self.backend: ClaimGeneratorBackend = backend or ExtractiveClaimBackend()

    def _abstain_result(self, reason: str, unsupported_claims: list[str] | None = None) -> GenerationResult:
        return GenerationResult(
            status="ABSTAINED",
            response=(
                "I do not have sufficient verified knowledge-base evidence to answer this request "
                "safely. Please provide more specific details or contact Customer Support for assistance."
            ),
            citations=[],
            used_document_ids=[],
            grounding_confidence=0.0,
            supported_claims=[],
            unsupported_claims=unsupported_claims or [],
            abstention_reason=reason,
        )

    def _escalate_result(self, reason: str) -> GenerationResult:
        return GenerationResult(
            status="ESCALATED",
            response=(
                "This request involves ambiguous or conflicting information across support topics and "
                "requires human specialist review. Your inquiry has been flagged for Support escalation."
            ),
            citations=[],
            used_document_ids=[],
            grounding_confidence=0.0,
            supported_claims=[],
            unsupported_claims=[],
            abstention_reason=reason,
        )

    def _extract_retrieved_ids(self, retrieved_documents: list[Any] | None) -> set[str]:
        if not retrieved_documents:
            return set()
        ids: set[str] = set()
        for item in retrieved_documents:
            if isinstance(item, KBDocument):
                ids.add(item.document_id)
            elif isinstance(item, dict) and "document_id" in item:
                ids.add(str(item["document_id"]))
        return ids

    def generate(
        self,
        query: str,
        retrieved_documents: list[Any] | None,
        evidence_assessment: EvidenceAssessment | None,
        candidate_claims: list[tuple[str, str]] | None = None,
    ) -> GenerationResult:
        """Generate an evidence-gated, citation-verified response."""
        if evidence_assessment is None or not isinstance(evidence_assessment, EvidenceAssessment):
            return self._abstain_result("missing_or_invalid_evidence_assessment")

        if not normalize_query(query):
            return self._abstain_result("empty_query")

        # 4.1 Evidence-gated control: never override ABSTAIN or ESCALATE.
        if evidence_assessment.decision == "ABSTAIN":
            return self._abstain_result(
                evidence_assessment.abstention_reason or "insufficient_evidence"
            )

        if evidence_assessment.decision == "ESCALATE":
            return self._escalate_result(
                evidence_assessment.abstention_reason or "ambiguous_or_conflicting_evidence"
            )

        if evidence_assessment.decision != "ANSWER" or not evidence_assessment.sufficient_evidence:
            return self._abstain_result(
                evidence_assessment.abstention_reason or "evidence_not_sufficient"
            )

        retrieved_ids = self._extract_retrieved_ids(retrieved_documents)
        if not retrieved_ids:
            return self._abstain_result("empty_retrieved_documents")

        allowed_ids = {
            doc_id
            for doc_id in evidence_assessment.selected_document_ids
            if doc_id in retrieved_ids and doc_id in self.kb_by_id
        }
        if not allowed_ids:
            return self._abstain_result("no_valid_selected_documents")

        selected_docs = [
            self.kb_by_id[doc_id]
            for doc_id in evidence_assessment.selected_document_ids
            if doc_id in allowed_ids
        ]

        raw_claims = (
            candidate_claims
            if candidate_claims is not None
            else self.backend.extract_claims(query, selected_docs)
        )

        supported: list[dict[str, str]] = []
        unsupported: list[str] = []
        used_doc_ids_ordered: list[str] = []

        for claim_text, doc_id in raw_claims:
            if validate_claim_grounding(claim_text, doc_id, self.kb_by_id, allowed_ids):
                supported.append({"claim": claim_text, "document_id": doc_id})
                if doc_id not in used_doc_ids_ordered:
                    used_doc_ids_ordered.append(doc_id)
            else:
                unsupported.append(claim_text)

        if not supported:
            return self._abstain_result("grounding_validation_failed", unsupported_claims=unsupported)

        citations, _ = validate_citations(
            used_doc_ids_ordered,
            retrieved_doc_ids=retrieved_ids,
            allowed_doc_ids=allowed_ids,
            kb_by_id=self.kb_by_id,
        )
        if not citations:
            return self._abstain_result("citation_validation_failed", unsupported_claims=unsupported)

        valid_doc_ids = [c.document_id for c in citations]
        supported_filtered = [c for c in supported if c["document_id"] in set(valid_doc_ids)]
        if not supported_filtered:
            return self._abstain_result("no_cited_supported_claims", unsupported_claims=unsupported)

        body = " ".join(c["claim"] for c in supported_filtered)
        source_refs = ", ".join(f"[{c.document_id}: {c.document_title}]" for c in citations)
        response_text = f"{body} (Sources: {source_refs})"

        support_ratio = len(supported_filtered) / max(1, len(supported_filtered) + len(unsupported))
        grounding_confidence = round(
            min(0.99, 0.5 * evidence_assessment.evidence_confidence + 0.5 * support_ratio),
            4,
        )

        return GenerationResult(
            status="ANSWERED",
            response=response_text,
            citations=[c.to_dict() for c in citations],
            used_document_ids=valid_doc_ids,
            grounding_confidence=grounding_confidence,
            supported_claims=supported_filtered,
            unsupported_claims=unsupported,
            abstention_reason=None,
        )


def load_generation_eval(path: Path = DEFAULT_GENERATION_EVAL_PATH) -> list[dict[str, Any]]:
    """Load and validate the Task 4.2E generation evaluation JSONL dataset."""
    eval_path = Path(path)
    if not eval_path.exists():
        raise FileNotFoundError(f"Generation evaluation dataset not found: {eval_path}")

    records: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    req_fields = (
        "query_id",
        "query",
        "split",
        "expected_status",
        "required_facts",
        "relevant_document_ids",
        "required_citations",
    )
    with eval_path.open("r", encoding="utf-8") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            rec = json.loads(stripped)
            for req in req_fields:
                if req not in rec:
                    raise KeyError(f"Line {line_no} missing required field '{req}'")
            qid = str(rec["query_id"])
            if qid in seen_ids:
                raise ValueError(f"Duplicate query_id: {qid}")
            seen_ids.add(qid)
            if rec["expected_status"] not in VALID_STATUSES:
                raise ValueError(f"Invalid expected_status '{rec['expected_status']}' in {qid}")
            if rec["split"] not in {"dev", "val", "test"}:
                raise ValueError(f"Invalid split '{rec['split']}' in {qid}")
            records.append(rec)
    return records


def _safe_div(num: float, den: float) -> float:
    return round(num / den, 4) if den > 0 else 0.0


def evaluate_generation(
    retriever: Any,
    assessor: Any,
    generator: GroundedGenerator,
    records: list[dict[str, Any]],
    top_k: int = 5,
) -> dict[str, Any]:
    """Run end-to-end retrieval -> evidence -> grounded generation evaluation."""
    exp_answer = [r for r in records if r["expected_status"] == "ANSWERED"]
    exp_non_answer = [r for r in records if r["expected_status"] != "ANSWERED"]
    exp_abstain = [r for r in records if r["expected_status"] == "ABSTAINED"]
    exp_escalate = [r for r in records if r["expected_status"] == "ESCALATED"]

    status_counts = {"ANSWERED": 0, "ABSTAINED": 0, "ESCALATED": 0}
    ans_tp = ans_fn = non_ans_tn = non_ans_fp = 0
    strict_abstain_hit = strict_escalate_hit = 0

    fact_coverages: list[float] = []
    complete_responses = 0

    grounded_responses = 0
    total_supported_claims = 0
    total_unsupported_claims = 0
    validation_ok = 0

    total_emitted_citations = 0
    valid_emitted_citations = 0
    cit_tp = cit_fp = cit_fn = 0
    cit_complete = 0

    details: list[dict[str, Any]] = []

    for rec in records:
        retrieved = retriever.retrieve(rec["query"], top_k=top_k)
        assessment = assessor.assess(rec["query"])
        res = generator.generate(rec["query"], retrieved, assessment)

        status_counts[res.status] = status_counts.get(res.status, 0) + 1
        exp_status = rec["expected_status"]

        # Grounding validation check across all outputs
        all_claims_valid = all(
            validate_claim_grounding(
                c["claim"],
                c["document_id"],
                generator.kb_by_id,
                set(res.used_document_ids),
            )
            for c in res.supported_claims
        )
        if res.status == "ANSWERED":
            if all_claims_valid and len(res.supported_claims) > 0 and len(res.unsupported_claims) == 0:
                validation_ok += 1
                grounded_responses += 1
            total_supported_claims += len(res.supported_claims)
            total_unsupported_claims += len(res.unsupported_claims)
        else:
            if len(res.citations) == 0 and len(res.used_document_ids) == 0:
                validation_ok += 1

        # Citation validity against KB
        for cit in res.citations:
            total_emitted_citations += 1
            kb_doc = generator.kb_by_id.get(cit["document_id"])
            if (
                kb_doc is not None
                and cit["document_title"] == kb_doc.title
                and cit["source"] == kb_doc.source
            ):
                valid_emitted_citations += 1

        # End-to-end outcome tracking
        if exp_status == "ANSWERED":
            if res.status == "ANSWERED":
                ans_tp += 1
            else:
                ans_fn += 1

            req_facts = rec["required_facts"]
            norm_resp = normalize_query(res.response)
            if req_facts and res.status == "ANSWERED":
                matched_facts = sum(1 for f in req_facts if normalize_query(f) in norm_resp)
                cov = matched_facts / len(req_facts)
            else:
                cov = 0.0
            fact_coverages.append(cov)
            if cov == 1.0:
                complete_responses += 1

            pred_cits = {c["document_id"] for c in res.citations}
            req_cits = set(rec["required_citations"])
            cit_tp += len(pred_cits & req_cits)
            cit_fp += len(pred_cits - req_cits)
            cit_fn += len(req_cits - pred_cits)
            if req_cits.issubset(pred_cits) and res.status == "ANSWERED":
                cit_complete += 1
        else:
            if res.status != "ANSWERED":
                non_ans_tn += 1
            else:
                non_ans_fp += 1
            if exp_status == "ABSTAINED" and res.status == "ABSTAINED":
                strict_abstain_hit += 1
            if exp_status == "ESCALATED" and res.status == "ESCALATED":
                strict_escalate_hit += 1

        details.append(
            {
                "query_id": rec["query_id"],
                "split": rec["split"],
                "query_type": rec["query_type"],
                "query": rec["query"],
                "expected_status": exp_status,
                "actual_status": res.status,
                "used_document_ids": res.used_document_ids,
                "required_citations": rec["required_citations"],
                "grounding_confidence": res.grounding_confidence,
                "abstention_reason": res.abstention_reason,
                "response": res.response,
            }
        )

    cit_prec = _safe_div(cit_tp, cit_tp + cit_fp)
    cit_rec = _safe_div(cit_tp, cit_tp + cit_fn)
    cit_f1 = _safe_div(2 * cit_prec * cit_rec, cit_prec + cit_rec)

    return {
        "total": len(records),
        "status_counts": status_counts,
        "response_quality": {
            "answerable_response_rate": _safe_div(ans_tp, len(exp_answer)),
            "correct_abstention_rate": _safe_div(non_ans_tn, len(exp_non_answer)),
            "response_coverage": _safe_div(status_counts["ANSWERED"], len(records)),
            "required_fact_coverage": round(
                sum(fact_coverages) / len(fact_coverages), 4
            )
            if fact_coverages
            else 0.0,
            "response_completeness": _safe_div(complete_responses, len(exp_answer)),
        },
        "grounding": {
            "grounded_response_rate": _safe_div(grounded_responses, status_counts["ANSWERED"]),
            "supported_factual_claim_rate": _safe_div(
                total_supported_claims, total_supported_claims + total_unsupported_claims
            ),
            "unsupported_claim_rate": _safe_div(
                total_unsupported_claims, total_supported_claims + total_unsupported_claims
            ),
            "grounding_validation_accuracy": _safe_div(validation_ok, len(records)),
        },
        "citations": {
            "citation_validity_rate": _safe_div(valid_emitted_citations, total_emitted_citations),
            "citation_precision": cit_prec,
            "citation_recall": cit_rec,
            "citation_f1": cit_f1,
            "citation_completeness": _safe_div(cit_complete, len(exp_answer)),
        },
        "end_to_end": {
            "correct_answer_rate": _safe_div(ans_tp, len(exp_answer)),
            "correct_abstention_rate": _safe_div(non_ans_tn, len(exp_non_answer)),
            "incorrect_answer_rate": _safe_div(non_ans_fp, len(exp_non_answer)),
            "incorrect_abstention_rate": _safe_div(ans_fn, len(exp_answer)),
            "strict_abstain_match_rate": _safe_div(strict_abstain_hit, len(exp_abstain)),
            "human_escalation_recall": _safe_div(strict_escalate_hit, len(exp_escalate)),
            "escalated_count": status_counts["ESCALATED"],
        },
        "details": details,
    }

