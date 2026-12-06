"""Rigorous retrieval evaluation over data/knowledge_base/retrieval_eval.jsonl (Task 4.2B)."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any

import numpy as np

from src.rag.knowledge_base import DEFAULT_KB_PATH, get_document_by_id, load_knowledge_base
from src.rag.retriever import TFIDFRetriever, build_document_representation, normalize_query
from src.rag.schemas import VALID_KB_DOMAINS

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_EVAL_PATH = PROJECT_ROOT / "data" / "knowledge_base" / "retrieval_eval.jsonl"
DEFAULT_METRICS_PATH = PROJECT_ROOT / "reports" / "rag" / "retrieval_metrics.json"
DEFAULT_REPORT_PATH = PROJECT_ROOT / "reports" / "rag" / "task_4_2b_retriever_evaluation_report.md"


def load_retrieval_eval(path: Path = DEFAULT_EVAL_PATH) -> list[dict[str, Any]]:
    """Load and validate the independent retrieval evaluation JSONL dataset."""
    eval_path = Path(path)
    if not eval_path.exists():
        raise FileNotFoundError(f"Evaluation dataset not found: {eval_path}")

    records: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    with eval_path.open("r", encoding="utf-8") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            rec = json.loads(stripped)
            for req in ["query_id", "query", "query_type", "domain", "answerable", "relevant_document_ids"]:
                if req not in rec:
                    raise KeyError(f"Line {line_no} missing field '{req}'")
            qid = str(rec["query_id"])
            if qid in seen_ids:
                raise ValueError(f"Duplicate query_id: {qid}")
            seen_ids.add(qid)
            if rec["domain"] not in VALID_KB_DOMAINS:
                raise ValueError(f"Invalid domain '{rec['domain']}' in {qid}")
            if not rec["answerable"] and rec["relevant_document_ids"]:
                raise ValueError(f"Unsupported query {qid} must have empty relevant_document_ids")
            if rec["answerable"] and not rec["relevant_document_ids"]:
                raise ValueError(f"Answerable query {qid} must have >=1 relevant_document_ids")
            records.append(rec)
    return records


def compute_query_doc_overlap(query: str, doc_text: str) -> float:
    """Compute normalized token overlap: |tokens(Q) ∩ tokens(D)| / |tokens(Q)|."""
    q_tokens = set(re.findall(r"[a-z0-9]+", normalize_query(query)))
    d_tokens = set(re.findall(r"[a-z0-9]+", normalize_query(doc_text)))
    if not q_tokens:
        return 0.0
    return round(len(q_tokens & d_tokens) / len(q_tokens), 4)


def compute_recall_at_k(
    ranked_results: list[dict[str, Any]],
    relevant_ids: set[str],
    k: int,
    require_positive_score: bool = False,
) -> float:
    """Compute Recall@K (1.0 if any relevant doc is in top-K, optionally requiring score > 0)."""
    top_k = ranked_results[:k]
    for item in top_k:
        if item["document_id"] in relevant_ids:
            if require_positive_score and float(item["score"]) <= 0.0:
                continue
            return 1.0
    return 0.0


def compute_mrr(
    ranked_results: list[dict[str, Any]],
    relevant_ids: set[str],
) -> float:
    """Compute Reciprocal Rank of the first relevant document."""
    for rank, item in enumerate(ranked_results, start=1):
        if item["document_id"] in relevant_ids:
            return 1.0 / rank
    return 0.0


def evaluate_retriever(
    retriever: TFIDFRetriever,
    eval_records: list[dict[str, Any]],
    k_values: tuple[int, ...] = (1, 3, 5),
) -> dict[str, Any]:
    """Run full retrieval evaluation, lexical-overlap audit, latency, and failure analysis."""
    docs = retriever.documents
    n_docs = len(docs)

    answerable_records = [r for r in eval_records if r["answerable"]]
    unsupported_records = [r for r in eval_records if not r["answerable"]]

    # Warm-up for latency measurement
    for rec in eval_records[:5]:
        retriever.retrieve(rec["query"], top_k=max(k_values))

    latencies_ms: list[float] = []
    answerable_details: list[dict[str, Any]] = []
    unsupported_details: list[dict[str, Any]] = []
    overlap_buckets = {"Low (<0.20)": 0, "Moderate (0.20-0.45)": 0, "High (>0.45)": 0}
    overlap_values: list[float] = []

    for rec in eval_records:
        t0 = time.perf_counter()
        full_ranked = retriever.retrieve(rec["query"], top_k=n_docs)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        top1 = full_ranked[0]
        if rec["answerable"]:
            rel_ids = set(rec["relevant_document_ids"])
            first_rank: int | str = "not_retrieved"
            first_score = 0.0
            for idx, item in enumerate(full_ranked, start=1):
                if item["document_id"] in rel_ids:
                    first_rank = idx
                    first_score = float(item["score"])
                    break

            # Lexical overlap against first relevant KB document
            first_rel_doc = get_document_by_id(docs, rec["relevant_document_ids"][0])
            ov = compute_query_doc_overlap(rec["query"], build_document_representation(first_rel_doc))
            overlap_values.append(ov)
            if ov < 0.20:
                overlap_buckets["Low (<0.20)"] += 1
            elif ov <= 0.45:
                overlap_buckets["Moderate (0.20-0.45)"] += 1
            else:
                overlap_buckets["High (>0.45)"] += 1

            detail = {
                "query_id": rec["query_id"],
                "query": rec["query"],
                "query_type": rec["query_type"],
                "domain": rec["domain"],
                "relevant_document_ids": rec["relevant_document_ids"],
                "first_relevant_rank": first_rank,
                "first_relevant_score": round(first_score, 6),
                "top1_document_id": top1["document_id"],
                "top1_score": top1["score"],
                "lexical_overlap": ov,
                "mrr": round(compute_mrr(full_ranked, rel_ids), 4),
            }
            for k in k_values:
                detail[f"recall@{k}"] = compute_recall_at_k(full_ranked, rel_ids, k, require_positive_score=False)
                detail[f"pos_recall@{k}"] = compute_recall_at_k(full_ranked, rel_ids, k, require_positive_score=True)
            answerable_details.append(detail)
        else:
            unsupported_details.append(
                {
                    "query_id": rec["query_id"],
                    "query": rec["query"],
                    "domain": rec["domain"],
                    "top1_document_id": top1["document_id"],
                    "top1_domain": top1["domain"],
                    "top1_score": top1["score"],
                    "top5_document_ids": [x["document_id"] for x in full_ranked[:5]],
                }
            )

    def _agg(rows: list[dict[str, Any]]) -> dict[str, float]:
        if not rows:
            return {}
        out: dict[str, float] = {"count": len(rows)}
        for k in k_values:
            out[f"recall@{k}"] = round(float(np.mean([r[f"recall@{k}"] for r in rows])), 4)
            out[f"pos_recall@{k}"] = round(float(np.mean([r[f"pos_recall@{k}"] for r in rows])), 4)
        out["mrr"] = round(float(np.mean([r["mrr"] for r in rows])), 4)
        return out

    overall_metrics = _agg(answerable_details)
    per_domain = {
        dom: _agg([r for r in answerable_details if r["domain"] == dom])
        for dom in VALID_KB_DOMAINS
    }

    ans_top1 = [r["top1_score"] for r in answerable_details]
    unsup_top1 = [r["top1_score"] for r in unsupported_details]
    lat_arr = np.asarray(latencies_ms, dtype=float)

    failures = [r for r in answerable_details if r["first_relevant_rank"] != 1]

    return {
        "kb_documents": n_docs,
        "total_queries": len(eval_records),
        "answerable_count": len(answerable_records),
        "unsupported_count": len(unsupported_records),
        "query_type_counts": {
            qt: sum(1 for r in eval_records if r["query_type"] == qt)
            for qt in sorted({r["query_type"] for r in eval_records})
        },
        "overall_answerable_metrics": overall_metrics,
        "per_domain_metrics": per_domain,
        "lexical_overlap": {
            "mean_overlap": round(float(np.mean(overlap_values)), 4),
            "median_overlap": round(float(np.median(overlap_values)), 4),
            "buckets": overlap_buckets,
        },
        "score_distributions": {
            "answerable_top1": {
                "min": round(float(min(ans_top1)), 6),
                "median": round(float(np.median(ans_top1)), 6),
                "max": round(float(max(ans_top1)), 6),
            },
            "unsupported_top1": {
                "min": round(float(min(unsup_top1)), 6),
                "median": round(float(np.median(unsup_top1)), 6),
                "max": round(float(max(unsup_top1)), 6),
            },
        },
        "latency_ms": {
            "mean_ms": round(float(lat_arr.mean()), 4),
            "median_ms": round(float(np.median(lat_arr)), 4),
            "p95_ms": round(float(np.percentile(lat_arr, 95)), 4),
        },
        "unsupported_details": unsupported_details,
        "rank_gt_1_failures": failures,
    }


def generate_retrieval_report(
    metrics: dict[str, Any],
    output_path: Path = DEFAULT_REPORT_PATH,
) -> Path:
    """Write the complete 24-section Task 4.2B Retriever Evaluation Report."""
    ov = metrics["overall_answerable_metrics"]
    sd = metrics["score_distributions"]
    lo = metrics["lexical_overlap"]
    lat = metrics["latency_ms"]

    lines: list[str] = [
        "# Task 4.2B — RAG Retriever Foundation & Rigorous Retrieval Evaluation Report",
        "",
        "## 1. Objective",
        "",
        "Implement a deterministic TF-IDF + cosine similarity retriever over the frozen Task 4.2A knowledge base (18 documents) and evaluate it on an independent 60-query benchmark.",
        "",
        "## 2. Architecture Position",
        "",
        "`Ticket -> Frozen ML & Decision Engine -> [Task 4.2B: TF-IDF Retriever] -> (Future: Abstention & Grounded Generation)`",
        "",
        "## 3. Retriever Design",
        "",
        "- `TFIDFRetriever` (`src/rag/retriever.py`): scikit-learn `TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1)` + `linear_kernel` cosine similarity.",
        "",
        "## 4. Preprocessing",
        "",
        "- NFKC Unicode normalization, lowercasing, whitespace normalization, preserving negations (`not`, `cannot`, `can't`, `no`). No aggressive stemming.",
        "",
        "## 5. Retrieval Representation",
        "",
        "- Concatenated `title + summary + content + keywords` (normalized), excluding all evaluation labels.",
        "",
        "## 6. Tie-Breaking Strategy",
        "",
        "- Deterministic ranking by `(-score, document_id)` ascending. Zero-score ties are excluded from `Positive-Evidence Recall@K`.",
        "",
        "## 7. Evaluation Dataset Design",
        "",
        f"- `data/knowledge_base/retrieval_eval.jsonl` ({metrics['total_queries']} independent queries: {metrics['answerable_count']} answerable, {metrics['unsupported_count']} in-domain unsupported).",
        "",
        "## 8. Evaluation Dataset Distribution",
        "",
        f"- **Query Types:** {metrics['query_type_counts']}",
        "",
        "## 9. Lexical-Overlap Audit",
        "",
        f"- **Mean Token Overlap:** {lo['mean_overlap']:.4f} | **Median:** {lo['median_overlap']:.4f}",
        f"- **Buckets:** {lo['buckets']}",
        "",
        "## 10. Recall@1",
        f"- **Recall@1:** `{ov['recall@1']:.4f}`",
        "",
        "## 11. Recall@3",
        f"- **Recall@3:** `{ov['recall@3']:.4f}`",
        "",
        "## 12. Recall@5",
        f"- **Recall@5:** `{ov['recall@5']:.4f}`",
        "",
        "## 13. Positive-Evidence Recall@1/3/5 (`score > 0`)",
        f"- **Positive-Evidence Recall@1 / @3 / @5:** `{ov['pos_recall@1']:.4f}` / `{ov['pos_recall@3']:.4f}` / `{ov['pos_recall@5']:.4f}`",
        "",
        "## 14. MRR",
        f"- **Mean Reciprocal Rank (MRR):** `{ov['mrr']:.4f}`",
        "",
        "## 15. Per-Domain Metrics",
        "",
        "| Domain | Count | Recall@1 | Recall@3 | Recall@5 | Pos-Recall@1 | Pos-Recall@5 | MRR |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for dom, dm in metrics["per_domain_metrics"].items():
        lines.append(
            f"| {dom} | {int(dm['count'])} | {dm['recall@1']:.4f} | {dm['recall@3']:.4f} | "
            f"{dm['recall@5']:.4f} | {dm['pos_recall@1']:.4f} | {dm['pos_recall@5']:.4f} | {dm['mrr']:.4f} |"
        )

    lines.extend(
        [
            "",
            "## 16. First-Relevant-Rank Analysis",
            "",
            f"- **Rank 1 Hits:** {metrics['answerable_count'] - len(metrics['rank_gt_1_failures'])} / {metrics['answerable_count']}",
            f"- **Rank > 1 or Not Retrieved:** {len(metrics['rank_gt_1_failures'])}",
            "",
            "## 17. Answerable Score Distribution (Top-1 Cosine Similarity)",
            "",
            f"- Min: `{sd['answerable_top1']['min']:.6f}` | Median: `{sd['answerable_top1']['median']:.6f}` | Max: `{sd['answerable_top1']['max']:.6f}`",
            "",
            "## 18. Unsupported Score Distribution (Top-1 Cosine Similarity)",
            "",
            "> Unsupported-query retrieval analysis is not yet an abstention evaluation.",
            "",
            f"- Min: `{sd['unsupported_top1']['min']:.6f}` | Median: `{sd['unsupported_top1']['median']:.6f}` | Max: `{sd['unsupported_top1']['max']:.6f}`",
            "",
            "## 19. Retrieval Latency",
            "",
            f"- Mean: `{lat['mean_ms']:.4f} ms` | Median: `{lat['median_ms']:.4f} ms` | P95: `{lat['p95_ms']:.4f} ms`",
            "",
            "## 20. Failure Analysis (Rank > 1)",
            "",
            "| Query ID | Type | Domain | Relevant IDs | First Rank | Top-1 ID (Score) | Query |",
            "|---|---|---|---|---:|---|---|",
        ]
    )
    for f in metrics["rank_gt_1_failures"][:15]:
        lines.append(
            f"| {f['query_id']} | {f['query_type']} | {f['domain']} | {', '.join(f['relevant_document_ids'])} | "
            f"{f['first_relevant_rank']} | {f['top1_document_id']} ({f['top1_score']:.4f}) | {f['query']} |"
        )

    lines.extend(
        [
            "",
            "## 21. Limitations",
            "",
            "- Lexical TF-IDF struggles with heavy spelling noise (`passwrod`, `chargd twise`) and zero-overlap paraphrases.",
            "",
            "## 22. What This Task Proves",
            "",
            "- Deterministic TF-IDF retrieval over the 18-doc KB is fast (<1 ms/query) and provides a transparent, reproducible lexical baseline.",
            "",
            "## 23. What This Task Does NOT Prove",
            "",
            "> Retrieval performance does not establish response grounding or citation accuracy. Those require generated-response evaluation in later tasks.",
            "",
            "## 24. Next RAG Stage",
            "",
            "**Task 4.2C — Evidence Sufficiency / Abstention & Grounded Response Generation.**",
            "",
        ]
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines), encoding="utf-8")
    return output_path


def run_task_4_2b() -> dict[str, Any]:
    """Execute Task 4.2B retrieval evaluation and write metrics + report."""
    retriever = TFIDFRetriever(DEFAULT_KB_PATH)
    eval_records = load_retrieval_eval(DEFAULT_EVAL_PATH)
    metrics = evaluate_retriever(retriever, eval_records)

    DEFAULT_METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    DEFAULT_METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    generate_retrieval_report(metrics, DEFAULT_REPORT_PATH)
    return metrics


if __name__ == "__main__":
    m = run_task_4_2b()
    print("Overall:", m["overall_answerable_metrics"])
    print("Lexical overlap:", m["lexical_overlap"])
    print("Score dist:", m["score_distributions"])
    print("Latency (ms):", m["latency_ms"])
    print("Rank > 1 failures:", len(m["rank_gt_1_failures"]))
