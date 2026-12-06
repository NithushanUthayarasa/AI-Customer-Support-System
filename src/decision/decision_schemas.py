"""Schemas and configurable thresholds for the Task 4.1 Decision Engine."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

# Operational heuristic thresholds (not calibrated probabilities)
INTENT_CONFIDENCE_THRESHOLD = 0.55       # LogisticRegression max_class_probability
SENTIMENT_CONFIDENCE_THRESHOLD = 0.75    # LinearSVC decision_function margin (not probability)
PRIORITY_CONFIDENCE_THRESHOLD = 0.40     # LogisticRegression supporting signal only

INTENT_TO_TEAM: dict[str, str] = {
    "Billing": "Finance",
    "Technical": "Technical Support",
    "Account": "Account Support",
    "Service": "Service Operations",
    "General": "Customer Support",
}

ESCALATION_REASON_BUSINESS = "BUSINESS_ESCALATION"
ESCALATION_REASON_ML_REVIEW = "ML_CONFIDENCE_REVIEW"
ESCALATION_REASON_NONE = "NONE"
CANONICAL_ESCALATION_REASON_TYPES: tuple[str, ...] = (
    ESCALATION_REASON_BUSINESS,
    ESCALATION_REASON_ML_REVIEW,
    ESCALATION_REASON_NONE,
)


def derive_escalation_reason_type(escalation_required: bool, needs_review: bool) -> str:
    """Derive explicit escalation/review reason type, prioritizing business escalation."""
    if escalation_required:
        return ESCALATION_REASON_BUSINESS
    if needs_review:
        return ESCALATION_REASON_ML_REVIEW
    return ESCALATION_REASON_NONE


@dataclass
class DecisionOutput:
    """Structured, auditable output of the deterministic Decision Engine."""

    operational_priority: str
    routing_team: str
    escalation_required: bool
    escalation_level: str
    needs_review: bool
    escalation_reason_type: str = ESCALATION_REASON_NONE
    secondary_intents: list[str] = field(default_factory=list)
    recommended_action: list[str] = field(default_factory=list)
    decision_reason: list[str] = field(default_factory=list)
    decision_source: list[str] = field(default_factory=list)
    ml_supporting_summary: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Return JSON-serializable dictionary representation."""
        return asdict(self)
