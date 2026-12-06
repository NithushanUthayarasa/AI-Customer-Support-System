"""End-to-end RAG resolution pipeline integrating Tasks 4.2A-4.2E (Task 4.2F).

Execution flow:
    Customer Query
      -> Input Validation
      -> TF-IDF Retrieval (Task 4.2B)
      -> Evidence Sufficiency Assessment (Task 4.2D)
      -> Grounded Response Generation & Citation Validation (Task 4.2E)
      -> RAGPipelineResult
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from src.rag.evidence import EvidenceAssessor, EvidenceThresholds
from src.rag.generator import GroundedGenerator, validate_citations
from src.rag.knowledge_base import DEFAULT_KB_PATH
from src.rag.retriever import TFIDFRetriever, normalize_query


@dataclass(frozen=True)
class RAGPipelineResult:
    """Structured end-to-end output of RAGPipeline.resolve."""

    query: str
    normalized_query: str
    retrieved_documents: list[dict[str, Any]]
    evidence_decision: str  # "ANSWER" | "ABSTAIN" | "ESCALATE"
    status: str  # "ANSWERED" | "ABSTAINED" | "ESCALATED"
    response: str
    citations: list[dict[str, str]]
    used_document_ids: list[str]
    grounding_confidence: float
    supported_claims: list[dict[str, str]]
    unsupported_claims: list[str]
    abstention_reason: str | None
    latency_ms: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class RAGPipeline:
    """Deterministic end-to-end RAG customer-support resolution pipeline."""

    def __init__(
        self,
        retriever: Any | None = None,
        assessor: EvidenceAssessor | None = None,
        generator: GroundedGenerator | None = None,
        kb_path: Path = DEFAULT_KB_PATH,
        top_k: int = 5,
        thresholds: EvidenceThresholds | None = None,
        retrieval_backend: str = "tfidf",
        semantic_model_name: str | None = None,
    ) -> None:
        if top_k < 2:
            raise ValueError(f"top_k must be >= 2, got {top_k}")
        if retrieval_backend not in {"tfidf", "semantic"}:
            raise ValueError(
                f"Unsupported retrieval_backend '{retrieval_backend}'. Expected 'tfidf' or 'semantic'."
            )
        self.kb_path = Path(kb_path)
        self.top_k = top_k
        self.retrieval_backend = retrieval_backend

        if retriever is not None:
            self.retriever = retriever
        elif retrieval_backend == "semantic":
            from src.rag.semantic_retriever import DEFAULT_SEMANTIC_MODEL, SemanticRetriever

            self.retriever = SemanticRetriever(
                kb_path=self.kb_path,
                model_name=semantic_model_name or DEFAULT_SEMANTIC_MODEL,
            )
        else:
            self.retriever = TFIDFRetriever(self.kb_path)

        self.assessor = assessor or EvidenceAssessor(
            self.retriever,
            thresholds=thresholds,
            top_k=self.top_k,
        )
        self.generator = generator or GroundedGenerator(kb_path=self.kb_path)

    def _invalid_input_result(self, raw_query: Any, norm_q: str, start_time: float) -> RAGPipelineResult:
        elapsed_ms = round((time.perf_counter() - start_time) * 1000.0, 4)
        safe_raw = "" if raw_query is None else str(raw_query)
        return RAGPipelineResult(
            query=safe_raw,
            normalized_query=norm_q,
            retrieved_documents=[],
            evidence_decision="ABSTAIN",
            status="ABSTAINED",
            response=(
                "Please provide a valid customer support question with specific details so I can "
                "search our knowledge base or route your request."
            ),
            citations=[],
            used_document_ids=[],
            grounding_confidence=0.0,
            supported_claims=[],
            unsupported_claims=[],
            abstention_reason="invalid_or_empty_query",
            latency_ms=elapsed_ms,
        )

    def resolve(self, query: Any) -> RAGPipelineResult:
        """Resolve a customer-support query through all RAG stages deterministically."""
        t0 = time.perf_counter()

        # Stage 1: Input Validation
        if not isinstance(query, str):
            return self._invalid_input_result(query, "", t0)
        norm_q = normalize_query(query)
        if not norm_q:
            return self._invalid_input_result(query, norm_q, t0)

        # Stage 2: TF-IDF Retrieval
        retrieved = self.retriever.retrieve(norm_q, top_k=self.top_k)
        retrieved_summary = [
            {
                "document_id": str(doc["document_id"]),
                "title": str(doc.get("title", "")),
                "domain": str(doc.get("domain", "")),
                "score": float(doc.get("score", 0.0)),
            }
            for doc in retrieved
            if isinstance(doc, dict) and "document_id" in doc
        ]

        # Stage 3: Evidence Sufficiency Assessment
        assessment = self.assessor.assess(norm_q)

        # Stage 4: Grounded Response Generation
        gen_res = self.generator.generate(query, retrieved_summary, assessment)

        # Stage 5: Final Citation & Safety Verification Gate
        final_status = gen_res.status
        final_response = gen_res.response
        final_citations = list(gen_res.citations)
        final_used_ids = list(gen_res.used_document_ids)
        final_confidence = gen_res.grounding_confidence
        final_supported = list(gen_res.supported_claims)
        final_unsupported = list(gen_res.unsupported_claims)
        final_reason = gen_res.abstention_reason

        if assessment.decision == "ABSTAIN" and final_status == "ANSWERED":
            final_status = "ABSTAINED"
            final_citations = []
            final_used_ids = []
            final_confidence = 0.0
            final_supported = []
            final_reason = assessment.abstention_reason or "evidence_gate_enforced"
        elif assessment.decision == "ESCALATE" and final_status == "ANSWERED":
            final_status = "ESCALATED"
            final_citations = []
            final_used_ids = []
            final_confidence = 0.0
            final_supported = []
            final_reason = assessment.abstention_reason or "escalation_gate_enforced"

        if final_status == "ANSWERED":
            retrieved_ids = {d["document_id"] for d in retrieved_summary}
            allowed_ids = set(assessment.selected_document_ids) & retrieved_ids
            candidate_ids = [c["document_id"] for c in final_citations if "document_id" in c]
            valid_cits, _ = validate_citations(
                candidate_ids,
                retrieved_doc_ids=retrieved_ids,
                allowed_doc_ids=allowed_ids,
                kb_by_id=self.generator.kb_by_id,
            )
            if not valid_cits:
                final_status = "ABSTAINED"
                final_response = (
                    "I do not have sufficient verified knowledge-base evidence to answer this request "
                    "safely. Please contact Customer Support for assistance."
                )
                final_citations = []
                final_used_ids = []
                final_confidence = 0.0
                final_supported = []
                final_reason = "pipeline_citation_validation_failed"
            else:
                final_citations = [c.to_dict() for c in valid_cits]
                final_used_ids = [c.document_id for c in valid_cits]
        else:
            final_citations = []
            final_used_ids = []

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 4)
        return RAGPipelineResult(
            query=query,
            normalized_query=norm_q,
            retrieved_documents=retrieved_summary,
            evidence_decision=assessment.decision,
            status=final_status,
            response=final_response,
            citations=final_citations,
            used_document_ids=final_used_ids,
            grounding_confidence=final_confidence,
            supported_claims=final_supported,
            unsupported_claims=final_unsupported,
            abstention_reason=final_reason,
            latency_ms=elapsed_ms,
        )


def evaluate_pipeline(
    pipeline: RAGPipeline,
    records: list[dict[str, Any]],
) -> dict[str, Any]:
    """Evaluate end-to-end RAGPipeline over labeled records (expected_status or expected_decision)."""
    status_counts = {"ANSWERED": 0, "ABSTAINED": 0, "ESCALATED": 0}
    correct_answers = 0
    correct_abstentions = 0
    incorrect_answers = 0
    incorrect_abstentions = 0
    total_exp_answer = 0
    total_exp_non_answer = 0

    total_citations = 0
    valid_citations = 0
    total_unsupported = 0
    latencies: list[float] = []
    failures: list[dict[str, Any]] = []

    for rec in records:
        res = pipeline.resolve(rec["query"])
        status_counts[res.status] = status_counts.get(res.status, 0) + 1
        latencies.append(res.latency_ms)
        total_unsupported += len(res.unsupported_claims)

        for cit in res.citations:
            total_citations += 1
            kb_doc = pipeline.generator.kb_by_id.get(cit["document_id"])
            if (
                kb_doc is not None
                and cit["document_title"] == kb_doc.title
                and cit["source"] == kb_doc.source
            ):
                valid_citations += 1

        exp_raw = rec.get("expected_status") or rec.get("expected_decision")
        if exp_raw is None and "answerable" in rec:
            exp_raw = "ANSWERED" if rec["answerable"] else "ABSTAINED"
        exp_answer = exp_raw in {"ANSWER", "ANSWERED"}

        if exp_answer:
            total_exp_answer += 1
            if res.status == "ANSWERED":
                correct_answers += 1
            else:
                incorrect_abstentions += 1
                failures.append(
                    {
                        "query_id": rec.get("query_id", ""),
                        "type": "incorrect_abstention",
                        "expected": exp_raw,
                        "actual": res.status,
                        "reason": res.abstention_reason,
                        "query": rec["query"],
                    }
                )
        else:
            total_exp_non_answer += 1
            if res.status != "ANSWERED":
                correct_abstentions += 1
            else:
                incorrect_answers += 1
                failures.append(
                    {
                        "query_id": rec.get("query_id", ""),
                        "type": "incorrect_answer",
                        "expected": exp_raw,
                        "actual": res.status,
                        "used_document_ids": res.used_document_ids,
                        "query": rec["query"],
                    }
                )

    avg_latency = round(sum(latencies) / len(latencies), 4) if latencies else 0.0
    cit_validity = round(valid_citations / total_citations, 4) if total_citations > 0 else 1.0

    return {
        "total_cases": len(records),
        "status_counts": status_counts,
        "expected_answer_cases": total_exp_answer,
        "expected_non_answer_cases": total_exp_non_answer,
        "correct_answers": correct_answers,
        "correct_abstentions": correct_abstentions,
        "incorrect_answers": incorrect_answers,
        "incorrect_abstentions": incorrect_abstentions,
        "citation_validity": cit_validity,
        "total_citations": total_citations,
        "valid_citations": valid_citations,
        "unsupported_claim_count": total_unsupported,
        "avg_latency_ms": avg_latency,
        "failures": failures,
    }
