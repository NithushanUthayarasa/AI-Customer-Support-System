"""Dashboard data loaders for live FastAPI analytics and offline evaluation artifacts (Task 4.4C)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.dashboard.api_client import DashboardAPIClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_MODELS_DIR = PROJECT_ROOT / "models"
DEFAULT_COMPARISON_JSON_PATH = PROJECT_ROOT / "reports" / "rag" / "task_4_2h_comparison_results.json"
DEFAULT_GENERATION_METRICS_PATH = PROJECT_ROOT / "reports" / "rag" / "task_4_2e_generation_metrics.json"

ALLOWED_TICKET_FIELDS: tuple[str, ...] = (
    "correlation_id",
    "ticket_id",
    "timestamp_utc",
    "intent_label",
    "sentiment_label",
    "priority_label",
    "operational_priority",
    "routing_team",
    "escalation_required",
    "escalation_level",
    "needs_review",
    "escalation_reason_type",
    "rag_status",
    "citation_document_ids",
    "processing_latency_ms",
)

CANONICAL_INTENTS: tuple[str, ...] = ("Billing", "Technical", "Account", "Service", "General")
CANONICAL_SENTIMENTS: tuple[str, ...] = ("Positive", "Neutral", "Negative")
CANONICAL_PRIORITIES: tuple[str, ...] = ("Low", "Medium", "High", "Critical")
CANONICAL_OPERATIONAL_PRIORITIES: tuple[str, ...] = ("Low", "Medium", "High", "Critical")
CANONICAL_ROUTING_TEAMS: tuple[str, ...] = (
    "Finance",
    "Technical Support",
    "Account Support",
    "Service Operations",
    "Customer Support",
)
CANONICAL_ESCALATION_REASON_TYPES: tuple[str, ...] = (
    "BUSINESS_ESCALATION",
    "ML_CONFIDENCE_REVIEW",
    "NONE",
)
ESCALATION_REASON_DISPLAY_LABELS: dict[str, str] = {
    "BUSINESS_ESCALATION": "Business Escalation",
    "ML_CONFIDENCE_REVIEW": "ML Confidence Review",
    "NONE": "No Escalation",
}


def reindex_category_counts(counts: dict[str, int] | None, canonical: tuple[str, ...]) -> dict[str, int]:
    """Defensively ensure all canonical categories exist with integer counts (0 when absent)."""
    src = counts or {}
    result = {key: int(src.get(key, 0)) for key in canonical}
    for key, val in src.items():
        if key not in result:
            result[key] = int(val)
    return result


class OfflineMetricsError(RuntimeError):
    """Raised when an offline evaluation artifact is missing or malformed."""


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise OfflineMetricsError("Required offline evaluation artifact is missing.")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise OfflineMetricsError("Offline evaluation artifact contains invalid JSON.") from exc
    if not isinstance(data, dict):
        raise OfflineMetricsError("Offline evaluation artifact has unexpected structure.")
    return data


def load_summary(client: DashboardAPIClient | None = None) -> dict[str, Any]:
    """Load live aggregate ticket analytics via FastAPI (never touches SQLite directly)."""
    active_client = client or DashboardAPIClient()
    raw = active_client.get_summary()
    return {
        "source": "live_api",
        "total_tickets": int(raw["total_tickets"]),
        "intent_counts": dict(raw["intent_counts"]),
        "sentiment_counts": dict(raw["sentiment_counts"]),
        "priority_counts": dict(raw["priority_counts"]),
        "operational_priority_counts": dict(raw["operational_priority_counts"]),
        "routing_team_counts": dict(raw["routing_team_counts"]),
        "escalation_count": int(raw["escalation_count"]),
        "human_review_count": int(raw["human_review_count"]),
        "business_escalation_count": int(raw.get("business_escalation_count", raw["escalation_count"])),
        "ml_confidence_review_count": int(raw.get("ml_confidence_review_count", 0)),
        "escalation_reason_counts": dict(raw.get("escalation_reason_counts", {})),
        "rag_status_counts": dict(raw["rag_status_counts"]),
        "citation_document_counts": dict(raw["citation_document_counts"]),
        "average_processing_latency_ms": float(raw["average_processing_latency_ms"]),
    }


def load_recent_tickets(
    limit: int = 50,
    order: str = "desc",
    client: DashboardAPIClient | None = None,
) -> list[dict[str, Any]]:
    """Load recent PII-free ticket outcomes via FastAPI, strictly filtering allowed fields."""
    active_client = client or DashboardAPIClient()
    payload = active_client.get_tickets(limit=limit, order=order)
    sanitized: list[dict[str, Any]] = []
    for row in payload["tickets"]:
        if not isinstance(row, dict):
            continue
        clean_row = {k: row.get(k) for k in ALLOWED_TICKET_FIELDS}
        clean_row["citation_document_ids"] = list(clean_row.get("citation_document_ids") or [])
        sanitized.append(clean_row)
    return sanitized


def load_classification_metrics(models_dir: Path = DEFAULT_MODELS_DIR) -> dict[str, Any]:
    """Load offline held-out test metrics from frozen ML model metadata JSONs."""
    intent_meta = _read_json(Path(models_dir) / "intent" / "intent_model_metadata.json")
    sentiment_meta = _read_json(Path(models_dir) / "sentiment" / "sentiment_model_metadata.json")
    priority_meta = _read_json(Path(models_dir) / "priority" / "priority_model_metadata.json")

    try:
        int_m = intent_meta["test_metrics"]
        sent_m = sentiment_meta["test_metrics"]
        prio_m = priority_meta["final_test_metrics"]
        return {
            "source": "offline_evaluation",
            "intent": {
                "model_type": str(intent_meta.get("model_type", "LogisticRegression")),
                "test_rows": int(intent_meta.get("test_rows", 0)),
                "accuracy": float(int_m["accuracy"]),
                "macro_precision": float(int_m["macro_precision"]),
                "macro_recall": float(int_m["macro_recall"]),
                "macro_f1": float(int_m["macro_f1"]),
                "supporting_only": False,
            },
            "sentiment": {
                "model_type": str(sentiment_meta.get("model_type", "LinearSVC")),
                "test_rows": int(sentiment_meta.get("test_rows", 0)),
                "accuracy": float(sent_m["accuracy"]),
                "macro_precision": float(sent_m["macro_precision"]),
                "macro_recall": float(sent_m["macro_recall"]),
                "macro_f1": float(sent_m["macro_f1"]),
                "supporting_only": False,
            },
            "priority": {
                "model_type": str(priority_meta.get("model_family", "LogisticRegression")),
                "test_rows": int(priority_meta.get("test_row_count", 0)),
                "accuracy": float(prio_m["accuracy"]),
                "macro_precision": float(prio_m["macro_precision"]),
                "macro_recall": float(prio_m["macro_recall"]),
                "macro_f1": float(prio_m["macro_f1"]),
                "supporting_only": True,
            },
        }
    except (KeyError, TypeError, ValueError) as exc:
        raise OfflineMetricsError("ML model metadata JSON is missing expected metric fields.") from exc


def load_rag_retrieval_metrics(
    comparison_path: Path = DEFAULT_COMPARISON_JSON_PATH,
) -> dict[str, Any]:
    """Load verified TF-IDF vs. Semantic retrieval metrics from Task 4.2H JSON."""
    data = _read_json(Path(comparison_path))
    try:
        tfidf = data["tfidf_retrieval"]
        sem = data["semantic_retrieval"]
        return {
            "source": "offline_evaluation",
            "answerable_count": int(tfidf["answerable_count"]),
            "unsupported_count": int(tfidf["unsupported_count"]),
            "tfidf": {
                "is_production_default": True,
                "recall@1": float(tfidf["overall_answerable"]["recall@1"]),
                "recall@3": float(tfidf["overall_answerable"]["recall@3"]),
                "recall@5": float(tfidf["overall_answerable"]["recall@5"]),
                "mrr": float(tfidf["overall_answerable"]["mrr"]),
                "latency_ms": dict(tfidf["latency_ms"]),
            },
            "semantic": {
                "is_production_default": False,
                "model_name": str(data["configuration"]["semantic"]["model_name"]),
                "recall@1": float(sem["overall_answerable"]["recall@1"]),
                "recall@3": float(sem["overall_answerable"]["recall@3"]),
                "recall@5": float(sem["overall_answerable"]["recall@5"]),
                "mrr": float(sem["overall_answerable"]["mrr"]),
                "latency_ms": dict(sem["latency_ms"]),
            },
        }
    except (KeyError, TypeError, ValueError) as exc:
        raise OfflineMetricsError("RAG comparison JSON is missing expected metric fields.") from exc


def load_rag_generation_metrics(
    metrics_path: Path = DEFAULT_GENERATION_METRICS_PATH,
) -> dict[str, Any]:
    """Load verified held-out Evidence (4.2D) & Generation (4.2E) metrics from JSON."""
    data = _read_json(Path(metrics_path))
    try:
        gen_m = data["metrics"]
        ev_m = data["evidence_held_out"]
        sample_count = int(data["sample_count"])
        ev_count = int(ev_m["test_count"])
        if sample_count <= 0 or ev_count <= 0:
            raise ValueError("Sample counts must be positive.")

        out = {
            "source": "offline_evaluation",
            "split": str(data["split"]),
            "evidence_held_out": {
                "test_count": ev_count,
                "accuracy": float(ev_m["accuracy"]),
                "false_answer_rate": float(ev_m["false_answer_rate"]),
                "false_abstention_rate": float(ev_m["false_abstention_rate"]),
            },
            "generation_held_out": {
                "test_count": sample_count,
                "answerable_response_rate": float(gen_m["answerable_response_rate"]),
                "correct_abstention_rate": float(gen_m["correct_abstention_rate"]),
                "required_fact_coverage": float(gen_m["required_fact_coverage"]),
                "grounded_response_rate": float(gen_m["grounded_response_rate"]),
                "citation_validity_rate": float(gen_m["citation_validity_rate"]),
                "citation_f1": float(gen_m["citation_f1"]),
            },
        }
        for section in (out["evidence_held_out"], out["generation_held_out"]):
            for k, v in section.items():
                if k != "test_count" and (v < 0.0 or v > 1.0):
                    raise ValueError(f"Metric '{k}' out of [0, 1] range.")
        return out
    except (KeyError, TypeError, ValueError) as exc:
        raise OfflineMetricsError("RAG generation metrics JSON is missing or has invalid fields.") from exc


def load_dashboard_data(
    limit: int = 50,
    client: DashboardAPIClient | None = None,
) -> dict[str, Any]:
    """Load unified live + offline data contract for the Streamlit dashboard."""
    active_client = client or DashboardAPIClient()
    return {
        "summary": load_summary(client=active_client),
        "recent_tickets": load_recent_tickets(limit=limit, client=active_client),
        "classification_metrics": load_classification_metrics(),
        "rag_retrieval_metrics": load_rag_retrieval_metrics(),
        "rag_generation_metrics": load_rag_generation_metrics(),
    }
