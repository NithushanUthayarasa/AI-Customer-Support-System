"""Comparative evaluation: Frozen TF-IDF vs Experimental Semantic Retrieval (Task 4.2H)."""

from __future__ import annotations

import json
import platform
import time
from pathlib import Path
from typing import Any

import numpy as np

from src.rag.evaluation import (
    DEFAULT_EVAL_PATH,
    compute_mrr,
    compute_recall_at_k,
    load_retrieval_eval,
)
from src.rag.knowledge_base import DEFAULT_KB_PATH
from src.rag.pipeline import RAGPipeline, evaluate_pipeline
from src.rag.retriever import TFIDFRetriever
from src.rag.schemas import VALID_KB_DOMAINS
from src.rag.semantic_retriever import DEFAULT_SEMANTIC_MODEL, SemanticRetriever

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_COMPARISON_JSON_PATH = PROJECT_ROOT / "reports" / "rag" / "task_4_2h_comparison_results.json"


def _aggregate_rows(rows: list[dict[str, Any]], k_values: tuple[int, ...] = (1, 3, 5)) -> dict[str, Any]:
    if not rows:
        return {"count": 0}
    out: dict[str, Any] = {"count": len(rows)}
    for k in k_values:
        out[f"recall@{k}"] = round(float(np.mean([r[f"recall@{k}"] for r in rows])), 4)
    out["mrr"] = round(float(np.mean([r["mrr"] for r in rows])), 4)
    return out


def evaluate_single_retriever(
    retriever: Any,
    eval_records: list[dict[str, Any]],
    repetitions: int = 5,
    k_values: tuple[int, ...] = (1, 3, 5),
) -> dict[str, Any]:
    """Evaluate a retriever over eval_records with identical ranking & latency protocol."""
    n_docs = len(retriever.documents)
    if n_docs == 0:
        raise ValueError("Retriever has 0 documents.")

    # Warm-up pass (excluded from warm query latency)
    for rec in eval_records[: min(5, len(eval_records))]:
        retriever.retrieve(rec["query"], top_k=max(k_values))

    answerable_details: list[dict[str, Any]] = []
    unsupported_details: list[dict[str, Any]] = []

    for rec in eval_records:
        ranked = retriever.retrieve(rec["query"], top_k=n_docs)
        top1 = ranked[0]
        if rec["answerable"]:
            rel_ids = set(rec["relevant_document_ids"])
            first_rank: int | str = "not_retrieved"
            first_score = 0.0
            for rank_idx, item in enumerate(ranked, start=1):
                if item["document_id"] in rel_ids:
                    first_rank = rank_idx
                    first_score = float(item["score"])
                    break
            row: dict[str, Any] = {
                "query_id": rec["query_id"],
                "query": rec["query"],
                "query_type": rec["query_type"],
                "domain": rec["domain"],
                "relevant_document_ids": list(rec["relevant_document_ids"]),
                "first_relevant_rank": first_rank,
                "first_relevant_score": round(first_score, 6),
                "top1_document_id": top1["document_id"],
                "top1_domain": top1["domain"],
                "top1_score": round(float(top1["score"]), 6),
                "mrr": round(compute_mrr(ranked, rel_ids), 6),
            }
            for k in k_values:
                row[f"recall@{k}"] = compute_recall_at_k(ranked, rel_ids, k, require_positive_score=False)
            answerable_details.append(row)
        else:
            unsupported_details.append(
                {
                    "query_id": rec["query_id"],
                    "query": rec["query"],
                    "domain": rec["domain"],
                    "top1_document_id": top1["document_id"],
                    "top1_domain": top1["domain"],
                    "top1_score": round(float(top1["score"]), 6),
                    "top3_document_ids": [x["document_id"] for x in ranked[:3]],
                }
            )

    # Warm query latency measured at top_k=5 across repeated passes over all 60 queries.
    latencies_ms: list[float] = []
    for _ in range(max(1, repetitions)):
        for rec in eval_records:
            t0 = time.perf_counter()
            retriever.retrieve(rec["query"], top_k=5)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    lat_arr = np.asarray(latencies_ms, dtype=float)
    unsup_scores = [u["top1_score"] for u in unsupported_details]
    pos_unsup = sum(1 for s in unsup_scores if s > 0.0)
    zero_unsup = sum(1 for s in unsup_scores if s <= 0.0)

    per_domain = {
        dom: _aggregate_rows([r for r in answerable_details if r["domain"] == dom], k_values)
        for dom in VALID_KB_DOMAINS
    }
    ans_query_types = sorted({r["query_type"] for r in answerable_details})
    per_query_type = {
        qt: _aggregate_rows([r for r in answerable_details if r["query_type"] == qt], k_values)
        for qt in ans_query_types
    }

    return {
        "kb_documents": n_docs,
        "total_queries": len(eval_records),
        "answerable_count": len(answerable_details),
        "unsupported_count": len(unsupported_details),
        "overall_answerable": _aggregate_rows(answerable_details, k_values),
        "per_domain": per_domain,
        "per_query_type": per_query_type,
        "unsupported": {
            "count": len(unsupported_details),
            "positive_score_count": pos_unsup,
            "zero_or_negative_score_count": zero_unsup,
            "top1_score_min": round(float(min(unsup_scores)), 6) if unsup_scores else 0.0,
            "top1_score_median": round(float(np.median(unsup_scores)), 6) if unsup_scores else 0.0,
            "top1_score_max": round(float(max(unsup_scores)), 6) if unsup_scores else 0.0,
            "details": unsupported_details,
        },
        "latency_ms": {
            "repetitions": max(1, repetitions),
            "total_timed_queries": len(latencies_ms),
            "mean_ms": round(float(lat_arr.mean()), 4),
            "median_ms": round(float(np.median(lat_arr)), 4),
            "p95_ms": round(float(np.percentile(lat_arr, 95)), 4),
        },
        "answerable_details": answerable_details,
    }


def compute_paired_stats(
    tfidf_rows: list[dict[str, Any]],
    semantic_rows: list[dict[str, Any]],
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute paired win/tie/loss counts and paired bootstrap 95% confidence intervals."""
    if len(tfidf_rows) != len(semantic_rows) or not tfidf_rows:
        raise ValueError("Paired rows must be non-empty and equal length.")

    n = len(tfidf_rows)
    r1_t = np.asarray([r["recall@1"] for r in tfidf_rows], dtype=float)
    r1_s = np.asarray([r["recall@1"] for r in semantic_rows], dtype=float)
    r3_t = np.asarray([r["recall@3"] for r in tfidf_rows], dtype=float)
    r3_s = np.asarray([r["recall@3"] for r in semantic_rows], dtype=float)
    r5_t = np.asarray([r["recall@5"] for r in tfidf_rows], dtype=float)
    r5_s = np.asarray([r["recall@5"] for r in semantic_rows], dtype=float)
    mrr_t = np.asarray([r["mrr"] for r in tfidf_rows], dtype=float)
    mrr_s = np.asarray([r["mrr"] for r in semantic_rows], dtype=float)

    def _wtl(a: np.ndarray, b: np.ndarray) -> dict[str, int]:
        # a = tfidf, b = semantic
        return {
            "semantic_wins": int(np.sum(b > a + 1e-12)),
            "ties": int(np.sum(np.abs(b - a) <= 1e-12)),
            "tfidf_wins": int(np.sum(a > b + 1e-12)),
        }

    rng = np.random.default_rng(seed)
    idx_samples = rng.integers(0, n, size=(n_bootstrap, n))

    def _ci_pair(t_arr: np.ndarray, s_arr: np.ndarray) -> dict[str, Any]:
        t_boot = t_arr[idx_samples].mean(axis=1)
        s_boot = s_arr[idx_samples].mean(axis=1)
        d_boot = s_boot - t_boot
        d_lo, d_hi = np.percentile(d_boot, [2.5, 97.5])
        return {
            "tfidf_ci95": [round(float(np.percentile(t_boot, 2.5)), 4), round(float(np.percentile(t_boot, 97.5)), 4)],
            "semantic_ci95": [round(float(np.percentile(s_boot, 2.5)), 4), round(float(np.percentile(s_boot, 97.5)), 4)],
            "diff_mean": round(float(s_arr.mean() - t_arr.mean()), 4),
            "diff_ci95": [round(float(d_lo), 4), round(float(d_hi), 4)],
            "statistically_significant_95": bool(d_lo > 0.0 or d_hi < 0.0),
        }

    return {
        "n_paired_queries": n,
        "n_bootstrap": n_bootstrap,
        "seed": seed,
        "win_tie_loss": {
            "recall@1": _wtl(r1_t, r1_s),
            "mrr": _wtl(mrr_t, mrr_s),
        },
        "bootstrap_ci95": {
            "recall@1": _ci_pair(r1_t, r1_s),
            "recall@3": _ci_pair(r3_t, r3_s),
            "recall@5": _ci_pair(r5_t, r5_s),
            "mrr": _ci_pair(mrr_t, mrr_s),
        },
    }


def run_task_4_2h(
    kb_path: Path = DEFAULT_KB_PATH,
    eval_path: Path = DEFAULT_EVAL_PATH,
    output_json_path: Path | None = DEFAULT_COMPARISON_JSON_PATH,
    repetitions: int = 5,
    semantic_model_name: str = DEFAULT_SEMANTIC_MODEL,
) -> dict[str, Any]:
    """Run the full reproducible TF-IDF vs Semantic comparative evaluation."""
    eval_records = load_retrieval_eval(eval_path)

    # 1. TF-IDF build timing
    t0 = time.perf_counter()
    tfidf_ret = TFIDFRetriever(kb_path=kb_path)
    tfidf_build_ms = round((time.perf_counter() - t0) * 1000.0, 4)

    # 2. Semantic model load + FAISS index build timing
    t1 = time.perf_counter()
    sem_ret = SemanticRetriever(kb_path=kb_path, model_name=semantic_model_name)
    sem_build_ms = round((time.perf_counter() - t1) * 1000.0, 4)

    # 3. Cold first-query latency on fresh query (after index built)
    t_first = time.perf_counter()
    sem_ret.retrieve(eval_records[0]["query"], top_k=5)
    sem_first_query_ms = round((time.perf_counter() - t_first) * 1000.0, 4)

    # Ensure both retrievers operate on identical KB document IDs
    tfidf_ids = [d.document_id for d in tfidf_ret.documents]
    sem_ids = [d.document_id for d in sem_ret.documents]
    if tfidf_ids != sem_ids:
        raise RuntimeError("KB document ID mismatch between TF-IDF and Semantic retrievers.")

    tfidf_eval = evaluate_single_retriever(tfidf_ret, eval_records, repetitions=repetitions)
    sem_eval = evaluate_single_retriever(sem_ret, eval_records, repetitions=repetitions)
    paired_stats = compute_paired_stats(
        tfidf_eval["answerable_details"],
        sem_eval["answerable_details"],
    )

    # 4. Separate Phase 6 Pipeline Diagnostic
    pipe_tfidf = RAGPipeline(retriever=tfidf_ret)
    pipe_sem = RAGPipeline(retriever=sem_ret)
    pipe_diag_tfidf = evaluate_pipeline(pipe_tfidf, eval_records)
    pipe_diag_sem = evaluate_pipeline(pipe_sem, eval_records)

    # Strip per-query failures/details from top-level summary where appropriate while keeping auditability
    results: dict[str, Any] = {
        "benchmark": {
            "kb_path": str(kb_path),
            "eval_path": str(eval_path),
            "kb_documents": len(tfidf_ids),
            "total_queries": len(eval_records),
            "answerable_queries": tfidf_eval["answerable_count"],
            "unsupported_queries": tfidf_eval["unsupported_count"],
        },
        "configuration": {
            "python_version": platform.python_version(),
            "tfidf": {"ngram_range": [1, 2], "sublinear_tf": True, "min_df": 1},
            "semantic": {
                "model_name": semantic_model_name,
                "embedding_dim": sem_ret.embedding_dim,
                "index_type": "IndexFlatIP",
                "normalized_cosine": True,
            },
            "repetitions_for_latency": repetitions,
        },
        "build_times_ms": {
            "tfidf_build_ms": tfidf_build_ms,
            "semantic_model_load_and_index_build_ms": sem_build_ms,
            "semantic_first_query_ms": sem_first_query_ms,
        },
        "tfidf_retrieval": tfidf_eval,
        "semantic_retrieval": sem_eval,
        "paired_statistics": paired_stats,
        "pipeline_diagnostic": {
            "tfidf_pipeline": pipe_diag_tfidf,
            "semantic_pipeline": pipe_diag_sem,
        },
    }

    if output_json_path is not None:
        out_path = Path(output_json_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    return results
