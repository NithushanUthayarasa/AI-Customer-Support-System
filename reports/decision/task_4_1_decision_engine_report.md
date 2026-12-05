# Task 4.1 — Decision Engine & Business Rules Foundation Report

## 1. Objective

Build a deterministic, auditable **Decision Engine** that consumes the frozen ML outputs (**Intent**, **Sentiment**, and **Priority** as a supporting signal) and applies explicit business rules to produce Operational Priority, Routing Team, Escalation Decision, Recommended Actions, and Decision Reasons.

## 2. Architecture

```text
Ticket (Subject + Description)
  │
  ├── Intent ML (LogisticRegression + Word TF-IDF)
  ├── Sentiment ML (LinearSVC + Char TF-IDF)
  └── Priority ML (LogisticRegression + Word TF-IDF) [Supporting Signal Only]
          │
          ▼
   Decision Engine (src/decision/decision_engine.py)
          │
          ├── Operational Priority (Critical / High / Medium / Low)
          ├── Routing Team (Finance / Technical Support / Account Support / Service Operations / General Support)
          ├── Escalation (escalation_required, escalation_level, needs_review)
          ├── Recommended Action
          └── Audit Explanation (decision_reason, decision_source)
```

## 3. Inputs

- `ticket_text`: `{"subject": str, "description": str}`
- `ml_predictions`:
  - `intent`: `{"label": str, "confidence": float}` (`predict_proba` max-class probability)
  - `sentiment`: `{"label": str, "score": float}` (`LinearSVC.decision_function` margin; **not a probability**)
  - `priority`: `{"label": str, "confidence": float}` (`predict_proba` max-class probability; supporting signal only)

## 4. Output Schema

`DecisionOutput` (`src/decision/decision_schemas.py`) returns:
- `operational_priority`, `routing_team`, `escalation_required`, `escalation_level`, `needs_review`, `secondary_intents`, `recommended_action`, `decision_reason`, `decision_source`, `ml_supporting_summary`.

## 5. Routing Rules

- `Billing` -> `Finance`
- `Technical` -> `Technical Support`
- `Account` -> `Account Support`
- `Service` -> `Service Operations`
- `General` -> `General Support`

## 6. Operational Priority Rules

- **Critical:** Severe business/service outage (e.g., POS/system failure preventing payments, payment processing unavailable, widespread outage).
- **High:** Financial risk / duplicate or unauthorized charge, billing dispute, or prolonged unresolved complaint (e.g., 3-day no response).
- **Medium:** Standard support issues (`Account`, `Service`, non-critical `Technical`, standard `Billing`).
- **Low:** General informational or product recommendation inquiries (`General`).

## 7. Escalation Rules

- `escalation_required=True` and `Immediate Human Escalation` for Critical outage/payment-processing blocks.
- `escalation_required=True` and `Human Review` for duplicate/disputed charges or prolonged unresolved complaints.
- `needs_review=True` and `Human Review` when `Intent` probability falls below `INTENT_CONFIDENCE_THRESHOLD` (`0.55`).

## 8. Rule Precedence

1. Critical safety / business-impact outage rules (`CRITICAL_OUTAGE_PATTERNS`)
2. Financial-risk / duplicate-charge rules (`FINANCIAL_RISK_PATTERNS`)
3. Prolonged unresolved complaint rules (`PROLONGED_UNRESOLVED_PATTERNS`)
4. Explicit ML Intent (with multi-complaint risk escalation)
5. Sentiment signal (`Negative` with sufficient decision margin)
6. ML Priority as supporting evidence only (non-authoritative)
7. Default operational priority (`Medium` / `Low`)

## 9. Confidence Handling

- `INTENT_CONFIDENCE_THRESHOLD = 0.55` (`predict_proba` max-class probability; operational heuristic, not calibrated).
- `SENTIMENT_CONFIDENCE_THRESHOLD = 0.75` (`LinearSVC.decision_function` margin; explicitly not a probability).
- `PRIORITY_CONFIDENCE_THRESHOLD = 0.40` (supporting signal threshold only).

## 10. Multiple-Complaint Handling

`detect_secondary_intents()` identifies co-occurring domain signals (e.g., `Account` lock + `Billing` duplicate charge). When financial risk co-occurs with `Account`/`Service`/`General`, primary routing prioritizes `Finance` (`Billing`) while preserving secondary intents in `secondary_intents`.

## 11. Assessment Examples (End-to-End with Frozen ML Models)

### Test Case 1 — Payment Complaint
- **Input:** `"Payment complaint"` / `"I was charged twice for my subscription, and nobody has responded for three days."`
- **Frozen ML Signals:** Intent=`Billing` (0.7540), Sentiment=`Neutral` (margin 0.5161), Priority=`Medium` (0.2988).
- **Decision Engine Output:** `operational_priority="High"`, `routing_team="Finance"`, `escalation_required=True`, `escalation_level="Human Review"`, actions include `"Verify the duplicate or disputed transaction"` and `"Escalate to Finance"`.

### Test Case 2 — POS Failure
- **Input:** `"POS system failure"` / `"Our POS system stopped working and we cannot process any payments."`
- **Frozen ML Signals:** Intent=`Technical` (0.7652), Sentiment=`Negative` (margin 2.5548), Priority=`High` (0.3488).
- **Decision Engine Output:** `operational_priority="Critical"`, `routing_team="Technical Support"`, `escalation_required=True`, `escalation_level="Immediate Human Escalation"`, actions include `"Investigate POS/payment-processing outage"` and `"Escalate immediately to Technical Support"`.

## 12. Test Results

- `tests/test_decision_engine.py`: **8 passed** (all 8 required scenarios verified).

## 13. Known Limitations

- Business rules rely on deterministic regex patterns and heuristic confidence thresholds rather than calibrated probabilities or customer-tier SLAs.
- Human validation of upstream weak-supervision labels remains pending.

## 14. Why ML Priority Is Only a Supporting Signal

> The frozen Priority classifier is not used as the sole determinant of operational priority because Task 3.4A demonstrated weak predictive signal and label inconsistency.
