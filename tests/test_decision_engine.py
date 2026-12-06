"""Automated tests for Task 4.1: Decision Engine & Business Rules."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.decision.decision_engine import DecisionEngine


def test_1_payment_complaint_end_to_end() -> None:
    """Test 1: Duplicate subscription charge + 3-day no response -> Billing / Finance / High / Escalation."""
    engine = DecisionEngine()
    res = engine.predict_and_decide(
        subject="Payment complaint",
        description="I was charged twice for my subscription, and nobody has responded for three days.",
    )
    assert res["routing_team"] == "Finance"
    assert res["operational_priority"] == "High"
    assert res["escalation_required"] is True
    assert res["escalation_level"] == "Human Review"
    assert any("Verify" in a for a in res["recommended_action"])
    assert any("Finance" in a for a in res["recommended_action"])


def test_2_pos_failure_end_to_end() -> None:
    """Test 2: POS failure preventing payments -> Technical Support / Critical / Immediate escalation."""
    engine = DecisionEngine()
    res = engine.predict_and_decide(
        subject="POS system failure",
        description="Our POS system stopped working and we cannot process any payments.",
    )
    assert res["routing_team"] == "Technical Support"
    assert res["operational_priority"] == "Critical"
    assert res["escalation_required"] is True
    assert res["escalation_level"] == "Immediate Human Escalation"


def test_3_normal_product_inquiry() -> None:
    """Test 3: Normal product inquiry -> Customer Support / Low / No escalation."""
    engine = DecisionEngine()
    res = engine.decide(
        {
            "ticket_text": {
                "subject": "Product recommendation",
                "description": "What features does this product include?",
            },
            "ml_predictions": {
                "intent": {"label": "General", "confidence": 0.92},
                "sentiment": {"label": "Neutral", "score": 1.10},
                "priority": {"label": "Low", "confidence": 0.32},
            },
        }
    )
    assert res["routing_team"] == "Customer Support"
    assert res["operational_priority"] in {"Low", "Medium"}
    assert res["escalation_required"] is False


def test_4_forgotten_password() -> None:
    """Test 4: Forgotten password -> Account Support / Medium / No escalation."""
    engine = DecisionEngine()
    res = engine.decide(
        {
            "ticket_text": {
                "subject": "Account access",
                "description": "I forgot my password and need a reset link.",
            },
            "ml_predictions": {
                "intent": {"label": "Account", "confidence": 0.95},
                "sentiment": {"label": "Neutral", "score": 0.90},
                "priority": {"label": "Medium", "confidence": 0.31},
            },
        }
    )
    assert res["routing_team"] == "Account Support"
    assert res["operational_priority"] == "Medium"
    assert res["escalation_required"] is False


def test_5_standard_technical_issue() -> None:
    """Test 5: Non-critical technical issue -> Technical Support / Medium / No escalation."""
    engine = DecisionEngine()
    res = engine.decide(
        {
            "ticket_text": {
                "subject": "Display issue",
                "description": "The font size setting resets when I restart the app.",
            },
            "ml_predictions": {
                "intent": {"label": "Technical", "confidence": 0.90},
                "sentiment": {"label": "Neutral", "score": 0.85},
                "priority": {"label": "Low", "confidence": 0.28},
            },
        }
    )
    assert res["routing_team"] == "Technical Support"
    assert res["operational_priority"] == "Medium"
    assert res["escalation_required"] is False


def test_6_duplicate_charge_without_delay() -> None:
    """Test 6: Duplicate charge without prolonged delay -> Finance / High / Escalation."""
    engine = DecisionEngine()
    res = engine.decide(
        {
            "ticket_text": {
                "subject": "Billing",
                "description": "I was charged twice for my monthly plan.",
            },
            "ml_predictions": {
                "intent": {"label": "Billing", "confidence": 0.88},
                "sentiment": {"label": "Negative", "score": 1.35},
                "priority": {"label": "Low", "confidence": 0.29},
            },
        }
    )
    assert res["routing_team"] == "Finance"
    assert res["operational_priority"] == "High"
    assert res["escalation_required"] is True


def test_7_multiple_complaints_account_and_duplicate_charge() -> None:
    """Test 7: Multiple complaints ('account is locked and charged twice') -> deterministic primary/secondary."""
    engine = DecisionEngine()
    res = engine.decide(
        {
            "ticket_text": {
                "subject": "Account & Billing",
                "description": "My account is locked and I was also charged twice.",
            },
            "ml_predictions": {
                "intent": {"label": "Account", "confidence": 0.72},
                "sentiment": {"label": "Negative", "score": 1.40},
                "priority": {"label": "Medium", "confidence": 0.30},
            },
        }
    )
    assert res["routing_team"] == "Finance"
    assert res["operational_priority"] == "High"
    assert res["escalation_required"] is True
    assert "Account" in res["secondary_intents"]


def test_8_low_confidence_sets_needs_review() -> None:
    """Test 8: Low ML Intent confidence below threshold sets needs_review=True."""
    engine = DecisionEngine()
    res = engine.decide(
        {
            "ticket_text": {
                "subject": "Question",
                "description": "Can you help me check my order?",
            },
            "ml_predictions": {
                "intent": {"label": "General", "confidence": 0.41},
                "sentiment": {"label": "Neutral", "score": 0.30},
                "priority": {"label": "Low", "confidence": 0.27},
            },
        }
    )
    assert res["needs_review"] is True
    assert res["escalation_level"] == "Human Review"


def test_9_hardened_financial_phrases_end_to_end() -> None:
    """Hardened financial-risk phrases override Technical/Account ML errors to Finance / High."""
    engine = DecisionEngine()
    financial_inputs = [
        ("Charged twice for subscription", "I was charged twice for my subscription, and nobody has responded for three days."),
        ("Billing question", "I do not recognize this charge on my account."),
        ("Unexpected billing charge", "I do not recognize this charge on my account and would like someone to investigate it."),
        ("Subscription issue", "I was double charged for my subscription."),
    ]
    for subj, desc in financial_inputs:
        res = engine.predict_and_decide(subj, desc)
        assert res["routing_team"] == "Finance", f"Failed Finance routing for: {subj}"
        assert res["operational_priority"] == "High"
        assert res["escalation_required"] is True


def test_10_hardened_general_info_and_technical_guard() -> None:
    """Product info routes to Customer Support / Low, while 'product stopped working' stays Technical."""
    engine = DecisionEngine()
    gen_res = engine.predict_and_decide(
        "Product information",
        "Can you tell me more about this product and whether it would be suitable for my needs?",
    )
    assert gen_res["routing_team"] == "Customer Support"
    assert gen_res["operational_priority"] == "Low"
    assert gen_res["escalation_required"] is False

    tech_res = engine.predict_and_decide(
        "Device issue",
        "The product stopped working and crashes when I open it.",
    )
    assert tech_res["routing_team"] == "Technical Support"


def test_11_hardened_service_cancellation_and_financial_precedence() -> None:
    """Service cancellation routes to Service Operations / Medium, unless paired with duplicate charge."""
    engine = DecisionEngine()
    svc_res = engine.predict_and_decide(
        "Cancel my service",
        "I would like to cancel my service because I no longer need it.",
    )
    assert svc_res["routing_team"] == "Service Operations"
    assert svc_res["operational_priority"] == "Medium"
    assert svc_res["escalation_required"] is False

    fin_res = engine.predict_and_decide(
        "Cancel subscription",
        "Cancel my subscription because I was charged twice.",
    )
    assert fin_res["routing_team"] == "Finance"
    assert fin_res["operational_priority"] == "High"
    assert fin_res["escalation_required"] is True


def test_12_paraphrase_regression_cases() -> None:
    """Task 4.1B paraphrase-robust regression tests across all domains."""
    engine = DecisionEngine()

    # 1. billed twice
    r1 = engine.predict_and_decide(
        "My card was billed twice",
        "I see two identical transactions for the same purchase on my card statement.",
    )
    assert r1["routing_team"] == "Finance"
    assert r1["operational_priority"] == "High"
    assert r1["escalation_required"] is True

    # 2. don't recognize this transaction
    r2 = engine.predict_and_decide(
        "I don't recognize this transaction",
        "There is a transaction on my account that I did not make.",
    )
    assert r2["routing_team"] == "Finance"
    assert r2["operational_priority"] == "High"
    assert r2["escalation_required"] is True

    # 3. checkout terminals are failing (outage > financial wording)
    r3 = engine.predict_and_decide(
        "Checkout terminals are failing",
        "All of our checkout terminals stopped processing card payments. Customers cannot complete purchases.",
    )
    assert r3["routing_team"] == "Technical Support"
    assert r3["operational_priority"] == "Critical"
    assert r3["escalation_level"] == "Immediate Human Escalation"

    # 4. which product should I buy
    r4 = engine.predict_and_decide(
        "Which product should I buy?",
        "I am comparing your available products and would like advice on which option is suitable for my needs.",
    )
    assert r4["routing_team"] == "Customer Support"
    assert r4["operational_priority"] == "Low"
    assert r4["escalation_required"] is False

    # 5. terminate my subscription
    r5 = engine.predict_and_decide(
        "Please terminate my subscription",
        "I no longer require the service and would like to stop my subscription.",
    )
    assert r5["routing_team"] == "Service Operations"
    assert r5["operational_priority"] == "Medium"
    assert r5["escalation_required"] is False

    # 6. cannot access my account + duplicate payment
    r6 = engine.predict_and_decide(
        "Account problem and duplicate payment",
        "I cannot access my account, and I also noticed that the same subscription payment appears twice.",
    )
    assert r6["routing_team"] == "Finance"
    assert r6["operational_priority"] == "High"
    assert r6["escalation_required"] is True
    assert "Account" in r6["secondary_intents"]

    # 7. genuine technical product failure
    r7 = engine.predict_and_decide(
        "The application crashes on startup",
        "Every time I launch the product it crashes and won't start.",
    )
    assert r7["routing_team"] == "Technical Support"
    assert r7["operational_priority"] == "Medium"

    # 8. unauthorized transaction
    r8 = engine.predict_and_decide(
        "Unauthorized transaction",
        "There is an unauthorized transaction on my billing statement.",
    )
    assert r8["routing_team"] == "Finance"
    assert r8["operational_priority"] == "High"
    assert r8["escalation_required"] is True


def test_13_escalation_reason_type_semantics_contract() -> None:
    """Task 4.4H: Verify explicit escalation_reason_type across all combinations."""
    from src.decision.decision_schemas import (
        ESCALATION_REASON_BUSINESS,
        ESCALATION_REASON_ML_REVIEW,
        ESCALATION_REASON_NONE,
        derive_escalation_reason_type,
    )

    engine = DecisionEngine()

    # 1. Business escalation (Billing duplicate charge + prolonged no response)
    biz = engine.predict_and_decide(
        "Double charge",
        "I was charged twice for my subscription and nobody has responded for three days.",
    )
    assert biz["escalation_required"] is True
    assert biz["escalation_reason_type"] == ESCALATION_REASON_BUSINESS
    assert biz["routing_team"] == "Finance"
    assert biz["operational_priority"] == "High"

    # 2. Critical escalation (POS outage)
    crit = engine.predict_and_decide(
        "POS outage",
        "Our POS system stopped working. We cannot process any customer payments.",
    )
    assert crit["escalation_required"] is True
    assert crit["escalation_reason_type"] == ESCALATION_REASON_BUSINESS
    assert crit["routing_team"] == "Technical Support"
    assert crit["operational_priority"] == "Critical"

    # 3. ML confidence review only (escalation_required=False, needs_review=True)
    ml_rev = engine.decide(
        {
            "ticket_text": {"subject": "Question", "description": "Hello, quick question about my account."},
            "ml_predictions": {
                "intent": {"label": "Account", "confidence": 0.42},
                "sentiment": {"label": "Neutral", "score": 0.9},
                "priority": {"label": "Medium", "confidence": 0.35},
            },
        }
    )
    assert ml_rev["escalation_required"] is False
    assert ml_rev["needs_review"] is True
    assert ml_rev["escalation_level"] == "Human Review"
    assert ml_rev["escalation_reason_type"] == ESCALATION_REASON_ML_REVIEW

    # 4. No escalation (both False)
    none_res = engine.decide(
        {
            "ticket_text": {"subject": "Info", "description": "General inquiry."},
            "ml_predictions": {
                "intent": {"label": "General", "confidence": 0.90},
                "sentiment": {"label": "Neutral", "score": 1.0},
                "priority": {"label": "Low", "confidence": 0.45},
            },
        }
    )
    assert none_res["escalation_required"] is False
    assert none_res["needs_review"] is False
    assert none_res["escalation_reason_type"] == ESCALATION_REASON_NONE

    # 5. Both flags True -> prioritizes BUSINESS_ESCALATION
    assert derive_escalation_reason_type(True, True) == ESCALATION_REASON_BUSINESS
