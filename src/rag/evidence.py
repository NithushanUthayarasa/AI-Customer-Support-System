"""Deterministic, auditable evidence-sufficiency and abstention layer (Task 4.2D).

Sits on top of the frozen Task 4.2B TF-IDF retriever:
    Query -> Frozen Retriever -> Top-K Candidates -> EvidenceSufficiencyAssessor -> ANSWER / ABSTAIN / ESCALATE
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from src.rag.retriever import TFIDFRetriever, build_document_representation, normalize_query

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_EVIDENCE_EVAL_PATH = PROJECT_ROOT / "data" / "knowledge_base" / "evidence_eval.jsonl"

# Standard English + support conversational stopwords (domain-neutral, no KB-specific terms).
STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "about",
        "actually",
        "after",
        "all",
        "already",
        "also",
        "am",
        "an",
        "and",
        "any",
        "are",
        "as",
        "at",
        "be",
        "because",
        "been",
        "before",
        "being",
        "between",
        "both",
        "but",
        "by",
        "can",
        "cannot",
        "could",
        "currently",
        "did",
        "do",
        "does",
        "doing",
        "done",
        "during",
        "each",
        "either",
        "for",
        "from",
        "get",
        "getting",
        "got",
        "had",
        "has",
        "have",
        "having",
        "hello",
        "help",
        "here",
        "hey",
        "hi",
        "how",
        "i",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "just",
        "know",
        "like",
        "long",
        "many",
        "may",
        "me",
        "might",
        "more",
        "most",
        "much",
        "must",
        "my",
        "need",
        "no",
        "not",
        "now",
        "of",
        "off",
        "often",
        "on",
        "one",
        "only",
        "or",
        "other",
        "our",
        "out",
        "over",
        "please",
        "possible",
        "really",
        "same",
        "see",
        "should",
        "so",
        "some",
        "still",
        "such",
        "tell",
        "than",
        "that",
        "the",
        "their",
        "them",
        "then",
        "there",
        "these",
        "they",
        "this",
        "those",
        "through",
        "to",
        "today",
        "too",
        "under",
        "up",
        "us",
        "use",
        "using",
        "very",
        "want",
        "was",
        "way",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "while",
        "who",
        "why",
        "will",
        "with",
        "without",
        "would",
        "you",
        "your",
    }
)


def tokenize_terms(text: str) -> list[str]:
    """Extract normalized alphanumeric tokens deterministically."""
    return re.findall(r"[a-z0-9]+", normalize_query(text))


def extract_content_tokens(text: str) -> list[str]:
    """Extract unique-preserving content tokens (excluding stopwords and 1-char noise)."""
    seen: set[str] = set()
    out: list[str] = []
    for tok in tokenize_terms(text):
        if tok in STOPWORDS or len(tok) <= 1:
            continue
        if tok not in seen:
            seen.add(tok)
            out.append(tok)
    return out


@dataclass(frozen=True)
class EvidenceThresholds:
    """Calibrated, transparent thresholds for evidence sufficiency."""

    min_score_floor: float = 0.07
    strong_score_threshold: float = 0.14
    min_content_coverage: float = 0.50
    min_idf_coverage: float = 0.45
    min_specific_coverage: float = 0.34
    max_oov_ratio: float = 0.40
    high_score_candidate_floor: float = 0.10
    conflict_score_floor: float = 0.08
    conflict_relative_gap_max: float = 0.15
    secondary_doc_ratio: float = 0.75


@dataclass(frozen=True)
class EvidenceAssessment:
    """Structured, auditable output of the evidence sufficiency layer."""

    sufficient_evidence: bool
    evidence_confidence: float
    selected_document_ids: list[str]
    evidence_reason: str
    abstention_reason: str | None
    decision: str  # "ANSWER" | "ABSTAIN" | "ESCALATE"
    signals: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class EvidenceAssessor:
    """Deterministic multi-signal evidence sufficiency assessor over TFIDFRetriever."""

    def __init__(
        self,
        retriever: TFIDFRetriever,
        thresholds: EvidenceThresholds | None = None,
        top_k: int = 5,
    ) -> None:
        if top_k < 2:
            raise ValueError(f"top_k must be >= 2 for gap/conflict assessment, got {top_k}")
        self.retriever = retriever
        self.thresholds = thresholds or EvidenceThresholds()
        self.top_k = top_k

        # Precompute corpus token document frequencies from the frozen KB only.
        self.n_docs = len(retriever.documents)
        self.doc_token_sets: dict[str, set[str]] = {}
        self.doc_freq: dict[str, int] = {}
        for doc in retriever.documents:
            toks = set(tokenize_terms(build_document_representation(doc)))
            self.doc_token_sets[doc.document_id] = toks
            for tok in toks:
                self.doc_freq[tok] = self.doc_freq.get(tok, 0) + 1

        # A term appearing in <= 25% of KB docs (min 3) is treated as specific/discriminative.
        self.specific_df_max = max(3, int(0.25 * self.n_docs))

    def _idf(self, token: str) -> float:
        df = self.doc_freq.get(token, 0)
        return math.log((self.n_docs + 1.0) / (df + 1.0)) + 1.0

    def compute_signals(self, query: str, candidates: list[dict[str, Any]]) -> dict[str, Any]:
        """Compute all transparent evidence signals for a query and its top-k candidates."""
        th = self.thresholds
        content_tokens = extract_content_tokens(query)
        if not content_tokens:
            content_tokens = tokenize_terms(query)

        if not candidates:
            return {
                "top1_score": 0.0,
                "top2_score": 0.0,
                "topk_mean_score": 0.0,
                "score_gap": 0.0,
                "relative_gap": 0.0,
                "high_scoring_count": 0,
                "domain_consistency": 0.0,
                "top1_domain": None,
                "top2_domain": None,
                "query_content_token_count": len(content_tokens),
                "top1_content_coverage": 0.0,
                "topk_content_coverage": 0.0,
                "idf_weighted_coverage": 0.0,
                "specific_term_coverage": 0.0,
                "oov_content_ratio": 1.0 if content_tokens else 0.0,
                "evidence_conflict": False,
                "missing_content_tokens": list(content_tokens),
            }

        top1 = candidates[0]
        top1_score = float(top1["score"])
        top2_score = float(candidates[1]["score"]) if len(candidates) > 1 else 0.0
        topk_scores = [float(c["score"]) for c in candidates]
        topk_mean = sum(topk_scores) / len(topk_scores)
        score_gap = round(top1_score - top2_score, 6)
        relative_gap = round((score_gap / top1_score) if top1_score > 0.0 else 0.0, 4)

        high_scoring = [c for c in candidates if float(c["score"]) >= th.high_score_candidate_floor]
        top3_pos = [c for c in candidates[:3] if float(c["score"]) > 0.0]
        if top3_pos:
            same_dom = sum(1 for c in top3_pos if c["domain"] == top1["domain"])
            domain_consistency = round(same_dom / len(top3_pos), 4)
        else:
            domain_consistency = 0.0

        top1_toks = self.doc_token_sets.get(top1["document_id"], set())
        topk_toks: set[str] = set()
        for c in candidates:
            if float(c["score"]) > 0.0:
                topk_toks |= self.doc_token_sets.get(c["document_id"], set())

        if content_tokens:
            covered_top1 = [t for t in content_tokens if t in top1_toks]
            covered_topk = [t for t in content_tokens if t in topk_toks]
            missing_top1 = [t for t in content_tokens if t not in top1_toks]
            oov_tokens = [t for t in content_tokens if self.doc_freq.get(t, 0) == 0]
            specific_tokens = [t for t in content_tokens if self.doc_freq.get(t, 0) <= self.specific_df_max]

            top1_cov = len(covered_top1) / len(content_tokens)
            topk_cov = len(covered_topk) / len(content_tokens)
            oov_ratio = len(oov_tokens) / len(content_tokens)

            total_idf = sum(self._idf(t) for t in content_tokens)
            covered_idf = sum(self._idf(t) for t in covered_top1)
            idf_cov = (covered_idf / total_idf) if total_idf > 0 else 0.0

            if specific_tokens:
                spec_cov = sum(1 for t in specific_tokens if t in top1_toks) / len(specific_tokens)
            else:
                # All query content tokens are high-DF terms; fall back to top1_cov.
                spec_cov = top1_cov
        else:
            missing_top1 = []
            top1_cov = 0.0
            topk_cov = 0.0
            oov_ratio = 0.0
            idf_cov = 0.0
            spec_cov = 0.0

        top2_domain = candidates[1]["domain"] if len(candidates) > 1 else None
        cross_domain_tie = (
            len(candidates) > 1
            and top2_score >= th.conflict_score_floor
            and relative_gap <= th.conflict_relative_gap_max
            and top2_domain != top1["domain"]
        )
        split_evidence_tie = (
            len(candidates) > 1
            and top2_score >= th.conflict_score_floor
            and relative_gap <= th.conflict_relative_gap_max
            and top1_cov < th.min_content_coverage
            and topk_cov >= top1_cov + 0.20
        )
        evidence_conflict = bool(cross_domain_tie or split_evidence_tie)

        return {
            "top1_score": round(top1_score, 6),
            "top2_score": round(top2_score, 6),
            "topk_mean_score": round(topk_mean, 6),
            "score_gap": score_gap,
            "relative_gap": relative_gap,
            "high_scoring_count": len(high_scoring),
            "domain_consistency": domain_consistency,
            "top1_domain": top1["domain"],
            "top2_domain": top2_domain,
            "query_content_token_count": len(content_tokens),
            "top1_content_coverage": round(top1_cov, 4),
            "topk_content_coverage": round(topk_cov, 4),
            "idf_weighted_coverage": round(idf_cov, 4),
            "specific_term_coverage": round(spec_cov, 4),
            "oov_content_ratio": round(oov_ratio, 4),
            "evidence_conflict": evidence_conflict,
            "missing_content_tokens": missing_top1,
        }

    def assess(self, query: str) -> EvidenceAssessment:
        """Assess whether frozen-retriever evidence is sufficient to answer a query."""
        th = self.thresholds
        norm_q = normalize_query(query)
        candidates = self.retriever.retrieve(query, top_k=self.top_k)
        signals = self.compute_signals(query, candidates)

        # Rule 1: Empty / no meaningful retrieval signal -> ABSTAIN
        if not norm_q or signals["top1_score"] < th.min_score_floor or signals["top1_content_coverage"] == 0.0:
            confidence = round(min(0.49, signals["top1_score"] * 2.0), 4)
            return EvidenceAssessment(
                sufficient_evidence=False,
                evidence_confidence=confidence,
                selected_document_ids=[],
                evidence_reason=(
                    f"Top-1 retrieval score ({signals['top1_score']:.4f}) or lexical coverage "
                    f"({signals['top1_content_coverage']:.2f}) is below the minimum evidence floor."
                ),
                abstention_reason="insufficient_retrieval_signal",
                decision="ABSTAIN",
                signals=signals,
            )

        # Rule 2: Ambiguous or conflicting evidence across competing documents -> ESCALATE
        if signals["evidence_conflict"] and (
            signals["top1_content_coverage"] < 0.80 or signals["oov_content_ratio"] <= th.max_oov_ratio
        ):
            # If high OOV ratio indicates an unsupported topic rather than true ambiguity, abstain instead.
            if signals["oov_content_ratio"] > th.max_oov_ratio:
                return EvidenceAssessment(
                    sufficient_evidence=False,
                    evidence_confidence=round(1.0 - signals["oov_content_ratio"], 4),
                    selected_document_ids=[],
                    evidence_reason=(
                        f"High out-of-vocabulary ratio ({signals['oov_content_ratio']:.2f}) indicates "
                        "concepts absent from the knowledge base."
                    ),
                    abstention_reason="unsupported_concepts_oov",
                    decision="ABSTAIN",
                    signals=signals,
                )

            competing_ids = [
                c["document_id"]
                for c in candidates[:2]
                if float(c["score"]) >= th.conflict_score_floor
            ]
            conf = round(max(0.25, min(0.55, signals["top1_score"] + 0.5 * signals["top1_content_coverage"])), 4)
            return EvidenceAssessment(
                sufficient_evidence=False,
                evidence_confidence=conf,
                selected_document_ids=competing_ids,
                evidence_reason=(
                    f"Ambiguous or competing evidence between {competing_ids} "
                    f"(relative_gap={signals['relative_gap']:.2f}, "
                    f"domain_consistency={signals['domain_consistency']:.2f})."
                ),
                abstention_reason="ambiguous_or_conflicting_evidence",
                decision="ESCALATE",
                signals=signals,
            )

        # Rule 3: High-similarity / moderate-similarity but missing key concepts -> ABSTAIN
        # Prevents RAG-Q057-like false answers where generic terms give high TF-IDF score.
        if signals["oov_content_ratio"] > th.max_oov_ratio:
            return EvidenceAssessment(
                sufficient_evidence=False,
                evidence_confidence=round(max(0.10, 0.50 * (1.0 - signals["oov_content_ratio"])), 4),
                selected_document_ids=[],
                evidence_reason=(
                    f"Top-1 score is {signals['top1_score']:.4f}, but {signals['oov_content_ratio']:.0%} "
                    f"of query content terms ({signals['missing_content_tokens']}) are absent from the KB."
                ),
                abstention_reason="unsupported_concepts_oov",
                decision="ABSTAIN",
                signals=signals,
            )

        if (
            signals["top1_content_coverage"] < th.min_content_coverage
            or signals["idf_weighted_coverage"] < th.min_idf_coverage
            or signals["specific_term_coverage"] < th.min_specific_coverage
        ):
            return EvidenceAssessment(
                sufficient_evidence=False,
                evidence_confidence=round(
                    min(0.49, 0.5 * signals["idf_weighted_coverage"] + 0.5 * signals["top1_content_coverage"]),
                    4,
                ),
                selected_document_ids=[],
                evidence_reason=(
                    f"Related document {candidates[0]['document_id']} (score={signals['top1_score']:.4f}) "
                    f"lacks sufficient concept coverage (content={signals['top1_content_coverage']:.2f}, "
                    f"idf={signals['idf_weighted_coverage']:.2f}, specific={signals['specific_term_coverage']:.2f})."
                ),
                abstention_reason="insufficient_concept_coverage",
                decision="ABSTAIN",
                signals=signals,
            )

        # Rule 4: Sufficient evidence -> ANSWER
        selected_ids = [candidates[0]["document_id"]]
        if len(candidates) > 1:
            top2 = candidates[1]
            if (
                float(top2["score"]) >= th.high_score_candidate_floor
                and float(top2["score"]) >= th.secondary_doc_ratio * signals["top1_score"]
                and top2["domain"] == candidates[0]["domain"]
            ):
                selected_ids.append(top2["document_id"])

        confidence = round(
            min(
                0.99,
                0.35 * min(1.0, signals["top1_score"] / max(th.strong_score_threshold, 1e-6))
                + 0.35 * signals["idf_weighted_coverage"]
                + 0.20 * signals["specific_term_coverage"]
                + 0.10 * signals["domain_consistency"],
            ),
            4,
        )
        return EvidenceAssessment(
            sufficient_evidence=True,
            evidence_confidence=confidence,
            selected_document_ids=selected_ids,
            evidence_reason=(
                f"Sufficient evidence in {selected_ids[0]} (score={signals['top1_score']:.4f}, "
                f"content_cov={signals['top1_content_coverage']:.2f}, "
                f"idf_cov={signals['idf_weighted_coverage']:.2f}, "
                f"specific_cov={signals['specific_term_coverage']:.2f})."
            ),
            abstention_reason=None,
            decision="ANSWER",
            signals=signals,
        )


def assess_evidence(
    query: str,
    retriever: TFIDFRetriever | None = None,
    thresholds: EvidenceThresholds | None = None,
    top_k: int = 5,
) -> EvidenceAssessment:
    """Convenience function to assess evidence sufficiency for a single query."""
    active_retriever = retriever or TFIDFRetriever()
    assessor = EvidenceAssessor(active_retriever, thresholds=thresholds, top_k=top_k)
    return assessor.assess(query)


def load_evidence_eval(path: Path = DEFAULT_EVIDENCE_EVAL_PATH) -> list[dict[str, Any]]:
    """Load and validate the Task 4.2D evidence sufficiency JSONL dataset."""
    eval_path = Path(path)
    if not eval_path.exists():
        raise FileNotFoundError(f"Evidence evaluation dataset not found: {eval_path}")

    records: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    with eval_path.open("r", encoding="utf-8") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            rec = json.loads(stripped)
            for req in ("query_id", "query", "expected_decision", "query_type", "rationale"):
                if req not in rec:
                    raise KeyError(f"Line {line_no} missing required field '{req}'")
            qid = str(rec["query_id"])
            if qid in seen_ids:
                raise ValueError(f"Duplicate query_id: {qid}")
            seen_ids.add(qid)
            if rec["expected_decision"] not in {"ANSWER", "ABSTAIN"}:
                raise ValueError(f"Invalid expected_decision '{rec['expected_decision']}' in {qid}")
            records.append(rec)
    return records


def _safe_div(num: float, den: float) -> float:
    return round(num / den, 4) if den > 0 else 0.0


def evaluate_evidence(
    assessor: EvidenceAssessor,
    records: list[dict[str, Any]],
) -> dict[str, Any]:
    """Evaluate evidence sufficiency decisions and compute safety/abstention metrics."""
    tp = fp = tn = fn = 0
    raw_decision_counts = {"ANSWER": 0, "ABSTAIN": 0, "ESCALATE": 0}
    details: list[dict[str, Any]] = []

    for rec in records:
        res = assessor.assess(rec["query"])
        raw_decision_counts[res.decision] = raw_decision_counts.get(res.decision, 0) + 1
        pred_binary = "ANSWER" if res.decision == "ANSWER" else "ABSTAIN"
        exp = rec["expected_decision"]

        if exp == "ANSWER" and pred_binary == "ANSWER":
            tp += 1
            outcome = "TP"
        elif exp == "ABSTAIN" and pred_binary == "ANSWER":
            fp += 1
            outcome = "FALSE_ANSWER"
        elif exp == "ABSTAIN" and pred_binary == "ABSTAIN":
            tn += 1
            outcome = "TN"
        else:
            fn += 1
            outcome = "FALSE_ABSTAIN"

        details.append(
            {
                "query_id": rec["query_id"],
                "split": rec.get("split", "all"),
                "query_type": rec["query_type"],
                "query": rec["query"],
                "expected_decision": exp,
                "raw_decision": res.decision,
                "pred_binary": pred_binary,
                "outcome": outcome,
                "selected_document_ids": res.selected_document_ids,
                "relevant_document_ids": rec.get("relevant_document_ids", []),
                "evidence_confidence": res.evidence_confidence,
                "abstention_reason": res.abstention_reason,
                "signals": res.signals,
            }
        )

    total = len(records)
    ans_prec = _safe_div(tp, tp + fp)
    ans_rec = _safe_div(tp, tp + fn)
    ans_f1 = _safe_div(2 * ans_prec * ans_rec, ans_prec + ans_rec)

    abs_prec = _safe_div(tn, tn + fn)
    abs_rec = _safe_div(tn, tn + fp)
    abs_f1 = _safe_div(2 * abs_prec * abs_rec, abs_prec + abs_rec)

    accuracy = _safe_div(tp + tn, total)
    false_answer_rate = _safe_div(fp, fp + tn)
    false_abstention_rate = _safe_div(fn, fn + tp)

    return {
        "total": total,
        "confusion_matrix": {"tp_answer": tp, "fp_false_answer": fp, "tn_abstain": tn, "fn_false_abstain": fn},
        "raw_decision_counts": raw_decision_counts,
        "overall": {
            "accuracy": accuracy,
            "precision_answer": ans_prec,
            "recall_answer": ans_rec,
            "f1_answer": ans_f1,
            "macro_f1": round((ans_f1 + abs_f1) / 2.0, 4),
        },
        "answer_metrics": {"precision": ans_prec, "recall": ans_rec, "f1": ans_f1},
        "abstain_metrics": {"precision": abs_prec, "recall": abs_rec, "f1": abs_f1},
        "safety_metrics": {
            "false_answer_rate": false_answer_rate,
            "false_abstention_rate": false_abstention_rate,
        },
        "details": details,
    }
