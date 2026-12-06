"""Deterministic Decision Engine combining frozen ML predictions and business rules."""

from __future__ import annotations

from typing import Any

import joblib
import numpy as np

from config.data_config import (
    INTENT_MODEL_PATH,
    INTENT_VECTORIZER_PATH,
    PRIORITY_MODEL_PATH,
    PRIORITY_VECTORIZER_PATH,
    SENTIMENT_MODEL_PATH,
    SENTIMENT_VECTORIZER_PATH,
)
from src.decision.decision_rules import (
    CRITICAL_OUTAGE_PATTERNS,
    FINANCIAL_RISK_PATTERNS,
    GENERAL_INFO_PATTERNS,
    PROLONGED_UNRESOLVED_PATTERNS,
    SERVICE_CANCELLATION_PATTERNS,
    TECHNICAL_FAILURE_GUARD_RE,
    detect_secondary_intents,
    match_rule_patterns,
    normalize_rule_text,
)
from src.decision.decision_schemas import (
    INTENT_CONFIDENCE_THRESHOLD,
    INTENT_TO_TEAM,
    PRIORITY_CONFIDENCE_THRESHOLD,
    SENTIMENT_CONFIDENCE_THRESHOLD,
    DecisionOutput,
    derive_escalation_reason_type,
)
from src.ml.text_preprocessing import build_model_text


class DecisionEngine:
    """Deterministic business-rule + ML-signal Decision Engine (no LLM / no RAG)."""

    def __init__(
        self,
        intent_threshold: float = INTENT_CONFIDENCE_THRESHOLD,
        sentiment_margin_threshold: float = SENTIMENT_CONFIDENCE_THRESHOLD,
        priority_threshold: float = PRIORITY_CONFIDENCE_THRESHOLD,
    ) -> None:
        self.intent_threshold = intent_threshold
        self.sentiment_margin_threshold = sentiment_margin_threshold
        self.priority_threshold = priority_threshold
        self._models_loaded = False
        self._intent_model: Any = None
        self._intent_vec: Any = None
        self._sent_model: Any = None
        self._sent_vec: Any = None
        self._prio_model: Any = None
        self._prio_vec: Any = None

    @property
    def is_ready(self) -> bool:
        """Return whether frozen ML model and vectorizer artifacts are loaded."""
        return bool(self._models_loaded)

    def load_models(self) -> None:
        """Public idempotent initialization for frozen ML model artifacts."""
        self._load_frozen_models()

    def _load_frozen_models(self) -> None:
        """Lazily load frozen Task 3.2-3.4 joblib artifacts (read-only)."""
        if self._models_loaded:
            return
        self._intent_model = joblib.load(INTENT_MODEL_PATH)
        self._intent_vec = joblib.load(INTENT_VECTORIZER_PATH)
        self._sent_model = joblib.load(SENTIMENT_MODEL_PATH)
        self._sent_vec = joblib.load(SENTIMENT_VECTORIZER_PATH)
        self._prio_model = joblib.load(PRIORITY_MODEL_PATH)
        self._prio_vec = joblib.load(PRIORITY_VECTORIZER_PATH)
        self._models_loaded = True

    def predict_ml_signals(self, subject: str, description: str) -> dict[str, Any]:
        """Run frozen Intent, Sentiment, and Priority models on intake text."""
        self._load_frozen_models()
        model_text = build_model_text(subject, description)

        x_int = self._intent_vec.transform([model_text])
        int_label = str(self._intent_model.predict(x_int)[0])
        int_conf = float(np.max(self._intent_model.predict_proba(x_int)[0]))

        x_sent = self._sent_vec.transform([model_text])
        sent_label = str(self._sent_model.predict(x_sent)[0])
        sent_margin = float(np.max(self._sent_model.decision_function(x_sent)[0]))

        x_prio = self._prio_vec.transform([model_text])
        prio_label = str(self._prio_model.predict(x_prio)[0])
        prio_conf = float(np.max(self._prio_model.predict_proba(x_prio)[0]))

        return {
            "intent": {"label": int_label, "confidence": round(int_conf, 4)},
            "sentiment": {"label": sent_label, "score": round(sent_margin, 4)},
            "priority": {"label": prio_label, "confidence": round(prio_conf, 4)},
        }

    def decide(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Compute deterministic Operational Priority, Routing, Escalation, and Explanation."""
        ticket_text = payload.get("ticket_text", {})
        subject = str(ticket_text.get("subject", ""))
        description = str(ticket_text.get("description", ""))
        norm_text = normalize_rule_text(subject, description)

        ml = payload.get("ml_predictions", {})
        intent_info = ml.get("intent", {})
        sent_info = ml.get("sentiment", {})
        prio_info = ml.get("priority", {})

        intent_label = str(intent_info.get("label", "General"))
        intent_conf = float(intent_info.get("confidence", 0.0))
        sent_label = str(sent_info.get("label", "Neutral"))
        sent_score = float(sent_info.get("score", 0.0))
        prio_label = str(prio_info.get("label", "Medium"))
        prio_conf = float(prio_info.get("confidence", 0.0))

        reasons: list[str] = []
        sources: list[str] = ["intent_model", "sentiment_model"]
        actions: list[str] = []

        critical_hits = match_rule_patterns(norm_text, CRITICAL_OUTAGE_PATTERNS)
        financial_hits = match_rule_patterns(norm_text, FINANCIAL_RISK_PATTERNS)
        prolonged_hits = match_rule_patterns(norm_text, PROLONGED_UNRESOLVED_PATTERNS)
        service_cancel_hits = match_rule_patterns(norm_text, SERVICE_CANCELLATION_PATTERNS)
        general_info_hits = (
            []
            if TECHNICAL_FAILURE_GUARD_RE.search(norm_text)
            else match_rule_patterns(norm_text, GENERAL_INFO_PATTERNS)
        )

        # Effective Intent Precedence:
        # 1. Critical outage -> Technical
        # 2. Financial risk (non-outage) -> Billing / Finance (overrides even Technical ML errors)
        # 4. Explicit domain rules (Service cancellation, General info)
        # 5. ML Intent
        effective_intent = intent_label
        deterministic_domain_matched = False

        if critical_hits:
            effective_intent = "Technical"
            deterministic_domain_matched = True
        elif financial_hits:
            if intent_label != "Billing":
                reasons.append(
                    f"Financial-risk rule overrode ML Intent ({intent_label} -> Billing)"
                )
            effective_intent = "Billing"
            deterministic_domain_matched = True
        elif service_cancel_hits:
            if intent_label != "Service":
                reasons.append(
                    f"Service-cancellation rule overrode ML Intent ({intent_label} -> Service)"
                )
            effective_intent = "Service"
            deterministic_domain_matched = True
            sources.append("business_rule:service_cancellation")
            reasons.extend(service_cancel_hits)
        elif general_info_hits:
            if intent_label != "General":
                reasons.append(
                    f"Product-information rule overrode ML Intent ({intent_label} -> General)"
                )
            effective_intent = "General"
            deterministic_domain_matched = True
            sources.append("business_rule:general_info")
            reasons.extend(general_info_hits)

        secondary_intents = detect_secondary_intents(norm_text, effective_intent)
        routing_team = INTENT_TO_TEAM.get(effective_intent, "Customer Support")
        reasons.append(f"Effective Intent: {effective_intent} (ML={intent_label}, conf={intent_conf:.2f})")

        # Confidence / ambiguity check (only flags needs_review when no high-priority deterministic rule resolved domain)
        needs_review = False
        if intent_conf < self.intent_threshold and not deterministic_domain_matched:
            needs_review = True
            reasons.append(
                f"Low Intent confidence ({intent_conf:.2f} < {self.intent_threshold:.2f}); human review flagged"
            )
        if sent_score < self.sentiment_margin_threshold:
            reasons.append(
                f"Low Sentiment decision margin ({sent_score:.2f} < {self.sentiment_margin_threshold:.2f}; non-probability score)"
            )

        # Operational Priority & Escalation Precedence:
        # 1. Critical outage / payment-processing failure
        if critical_hits:
            operational_priority = "Critical"
            escalation_required = True
            escalation_level = "Immediate Human Escalation"
            reasons.extend(critical_hits)
            sources.append("business_rule:critical_outage")
            actions = [
                "Investigate POS/payment-processing outage",
                f"Escalate immediately to {routing_team}",
            ]

        # 2 & 3. Financial-risk / duplicate / unauthorized charge or prolonged unresolved complaint
        elif financial_hits or prolonged_hits:
            operational_priority = "High"
            escalation_required = True
            escalation_level = "Human Review"
            reasons.extend(financial_hits)
            reasons.extend(prolonged_hits)
            if financial_hits:
                sources.append("business_rule:financial_risk")
                actions.append("Verify the duplicate or disputed transaction")
            if prolonged_hits:
                sources.append("business_rule:prolonged_unresolved")
            actions.append(f"Escalate to {routing_team}")

        # 4-8. Standard routing & default priority
        else:
            escalation_required = False
            escalation_level = "Standard Queue"
            if effective_intent == "General":
                operational_priority = "Low"
                actions = ["Provide product/general information response"]
            else:
                operational_priority = "Medium"
                actions = [f"Assign to {routing_team} standard queue"]

            if sent_label == "Negative" and sent_score >= self.sentiment_margin_threshold:
                reasons.append(f"Negative intake sentiment detected (margin={sent_score:.2f})")

        if secondary_intents:
            reasons.append(f"Secondary complaint(s) noted: {', '.join(secondary_intents)}")

        # Priority ML is strictly supporting evidence only
        sources.append("priority_model_supporting_signal")
        if prio_conf >= self.priority_threshold:
            reasons.append(
                f"Supporting ML Priority signal: {prio_label} (prob={prio_conf:.2f}; non-authoritative)"
            )

        if needs_review and not escalation_required:
            escalation_level = "Human Review"
            actions.append("Route for Human Escalation / triage due to low ML confidence")

        escalation_reason_type = derive_escalation_reason_type(escalation_required, needs_review)

        output = DecisionOutput(
            operational_priority=operational_priority,
            routing_team=routing_team,
            escalation_required=escalation_required,
            escalation_level=escalation_level,
            needs_review=needs_review,
            escalation_reason_type=escalation_reason_type,
            secondary_intents=secondary_intents,
            recommended_action=actions,
            decision_reason=reasons,
            decision_source=sources,
            ml_supporting_summary={
                "intent": intent_info,
                "sentiment": sent_info,
                "priority_supporting_only": prio_info,
            },
        )
        return output.to_dict()

    def predict_and_decide(self, subject: str, description: str) -> dict[str, Any]:
        """Run frozen ML models and apply deterministic Decision Engine rules."""
        ml_predictions = self.predict_ml_signals(subject, description)
        return self.decide(
            {
                "ticket_text": {"subject": subject, "description": description},
                "ml_predictions": ml_predictions,
            }
        )
