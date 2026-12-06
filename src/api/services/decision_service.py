"""Business-logic service layer for ML classification and Decision Engine routing."""

from __future__ import annotations

from typing import Any

from src.decision.decision_engine import DecisionEngine


class DecisionService:
    """Orchestrates frozen ML predictions and deterministic Decision Engine routing."""

    def __init__(self, decision_engine: DecisionEngine) -> None:
        self.decision_engine = decision_engine

    def classify(self, subject: str, description: str) -> dict[str, Any]:
        """Run frozen Intent, Sentiment, and Priority models without modifying scores."""
        raw = self.decision_engine.predict_ml_signals(subject, description)
        return {
            "intent": {
                "label": raw["intent"]["label"],
                "confidence": raw["intent"]["confidence"],
            },
            "sentiment": {
                "label": raw["sentiment"]["label"],
                "score": raw["sentiment"]["score"],
                "score_type": "decision_function_margin",
            },
            "priority": {
                "label": raw["priority"]["label"],
                "confidence": raw["priority"]["confidence"],
                "supporting_only": True,
            },
        }

    def decide(self, subject: str, description: str) -> dict[str, Any]:
        """Run trusted frozen ML models and deterministic Decision Engine rules."""
        return self.decision_engine.predict_and_decide(subject, description)
