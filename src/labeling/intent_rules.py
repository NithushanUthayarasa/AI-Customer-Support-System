"""Deterministic text normalization, intent detection rules, and conflict resolution."""

from __future__ import annotations

import re
from typing import Any

# Weak-supervision fallback mapping from original Ticket Type
TICKET_TYPE_SUPPORT_MAP: dict[str, str] = {
    "Billing inquiry": "Billing",
    "Refund request": "Billing",
    "Technical issue": "Technical",
    "Product inquiry": "General",
    "Cancellation request": "Service",
}

# Weighted keyword/phrase patterns per intent (stronger weight = more explicit signal)
# Generic words ("issue", "problem", "help", "assistance", "concern") have zero standalone weight.
BILLING_PATTERNS: list[tuple[str, int]] = [
    (r"\bcharged twice\b", 5),
    (r"\bduplicate charge\b", 5),
    (r"\bdouble charge\b", 5),
    (r"\bincorrect charge\b", 5),
    (r"\bunexpected charge\b", 5),
    (r"\bunauthorized billing\b", 5),
    (r"\brefund request\b", 4),
    (r"\brefund\b", 4),
    (r"\bmoney back\b", 4),
    (r"\bpayment issue\b", 4),
    (r"\bpayment declined\b", 4),
    (r"\bbilling\b", 4),
    (r"\binvoice\b", 4),
    (r"\bsubscription charge\b", 4),
    (r"\bovercharged\b", 4),
    (r"\bpayment\b", 2),
    (r"\bcharged\b", 2),
    (r"\bcharge\b", 2),
    (r"\bpaid\b", 1),
    (r"\bprice\b", 1),
]

TECHNICAL_PATTERNS: list[tuple[str, int]] = [
    (r"\bpos system stopped\b", 5),
    (r"\bpos terminal\b.*\b(broken|down|stopped|not working|fail)\b", 5),
    (r"\bstopped working\b", 5),
    (r"\bsystem down\b", 5),
    (r"\bsoftware bug\b", 4),
    (r"\bhardware issue\b", 4),
    (r"\bhardware failure\b", 4),
    (r"\bnetwork problem\b", 4),
    (r"\bnetwork failure\b", 4),
    (r"\bdisplay issue\b", 4),
    (r"\bdata loss\b", 4),
    (r"\bbattery life\b", 4),
    (r"\binstallation support\b", 4),
    (r"\binstallation failure\b", 4),
    (r"\bproduct setup\b", 4),
    (r"\bproduct compatibility\b", 4),
    (r"\bperipheral compatibility\b", 4),
    (r"\bconnection failure\b|\bconnectivity failure\b", 4),
    (r"\bsoftware failure\b|\bsoftware error\b|\bapplication failure\b", 4),
    (r"\bdevice failure\b|\bdevice not responding\b|\bsystem failure\b", 4),
    (r"\bcrashing\b|\bcrashes\b|\bcrash\b", 4),
    (r"\bbug\b", 3),
    (r"\berror code\b|\bunexpected errors\b|\berror\b", 3),
    (r"\bbroken\b", 3),
    (r"\bfails to connect\b|\bfailed to connect\b|\bdisconnecting intermittently\b", 4),
    (r"\bmalfunction\b|\bnot functioning properly\b", 4),
    (r"\btroubleshoot\b", 2),
    (r"\bnot working\b", 1),
    (r"\binstall\b|\bconfigure\b|\bsetup\b", 2),
]

ACCOUNT_PATTERNS: list[tuple[str, int]] = [
    (r"\baccount access\b", 5),
    (r"\bforgot my password\b|\bforgotten my password\b|\bforgot password\b", 5),
    (r"\breset.*password\b|\bpassword reset\b|\bpassword\b", 4),
    (r"\bcannot log in\b|\bcan't log in\b|\bunable to log in\b|\blog into my account\b|\blogging into my\b.*\baccount\b", 5),
    (r"\blogin\b|\blog in\b", 4),
    (r"\baccount locked\b|\baccount is locked\b|\blocked out\b", 5),
    (r"\bauthentication\b", 4),
    (r"\baccess my account\b|\baccess account\b", 4),
    (r"\baccount settings\b|\bchange my account email\b|\bprofile\b", 4),
    (r"\baccount recovery\b", 4),
]

SERVICE_PATTERNS: list[tuple[str, int]] = [
    (r"\bdelivery problem\b", 4),
    (r"\bcancellation request\b", 4),
    (r"\bcancel my service\b|\bcancel service\b|\bcancel my subscription\b", 5),
    (r"\bservice activation\b|\bservice be activated\b|\bservice.*not started\b", 5),
    (r"\bservice delivery\b|\bnot delivered\b", 4),
    (r"\bservice cancellation\b", 5),
    (r"\bservice plan\b", 4),
    (r"\bservice unavailable\b", 4),
    (r"\bcancel\b", 2),
    (r"\bdelivery\b|\bshipping\b", 2),
]

GENERAL_PATTERNS: list[tuple[str, int]] = [
    (r"\bproduct recommendation\b", 4),
    (r"\bwhat features\b|\bfeatures does this product\b|\bfeatures are included\b", 5),
    (r"\btell me more about this product\b", 5),
    (r"\bbusiness hours\b", 5),
    (r"\bgeneral information\b", 5),
    (r"\brecommendation\b", 3),
    (r"\bwhat steps\b", 1),
]


def normalize_text(text: Any) -> str:
    """Safely normalize text while preserving negation and failure words."""
    if text is None or (isinstance(text, float) and text != text):
        return ""
    cleaned = str(text).lower()
    cleaned = re.sub(r"[\r\n\t]+", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def combine_ticket_text(subject: Any, description: Any) -> tuple[str, str, str]:
    """Return normalized (subject, description, combined_text)."""
    subj_norm = normalize_text(subject)
    desc_norm = normalize_text(description)
    combined = f"{subj_norm} {desc_norm}".strip()
    return subj_norm, desc_norm, combined


def _score_patterns(
    subject_norm: str,
    desc_norm: str,
    patterns: list[tuple[str, int]],
) -> tuple[int, list[str]]:
    """Score weighted regex matches across Subject (1.5x boost) and Description."""
    score = 0
    matched: list[str] = []
    for pattern, weight in patterns:
        subj_hit = bool(re.search(pattern, subject_norm))
        desc_hit = bool(re.search(pattern, desc_norm))
        if subj_hit:
            score += int(round(weight * 1.5))
            matched.append(f"subj:{pattern}")
        if desc_hit:
            score += weight
            matched.append(f"desc:{pattern}")
    return score, matched


def detect_billing_intent(subject_norm: str, desc_norm: str) -> tuple[int, list[str]]:
    """Detect Billing intent signals."""
    return _score_patterns(subject_norm, desc_norm, BILLING_PATTERNS)


def detect_technical_intent(subject_norm: str, desc_norm: str) -> tuple[int, list[str]]:
    """Detect Technical intent signals."""
    return _score_patterns(subject_norm, desc_norm, TECHNICAL_PATTERNS)


def detect_account_intent(subject_norm: str, desc_norm: str) -> tuple[int, list[str]]:
    """Detect Account intent signals."""
    return _score_patterns(subject_norm, desc_norm, ACCOUNT_PATTERNS)


def detect_service_intent(subject_norm: str, desc_norm: str) -> tuple[int, list[str]]:
    """Detect Service intent signals."""
    return _score_patterns(subject_norm, desc_norm, SERVICE_PATTERNS)


def detect_general_intent(subject_norm: str, desc_norm: str) -> tuple[int, list[str]]:
    """Detect General intent signals."""
    return _score_patterns(subject_norm, desc_norm, GENERAL_PATTERNS)


def resolve_intent_conflict(
    scores: dict[str, int],
    subject_norm: str,
    desc_norm: str,
    ticket_type: str | None = None,
) -> dict[str, Any]:
    """Resolve overlapping intent signals using explicit root-cause precedence rules."""
    combined = f"{subject_norm} {desc_norm}".strip()

    # Conflict Rule 1: Technical failure blocking payments (e.g., broken POS terminal) -> Technical
    pos_or_tech_failure = bool(
        re.search(r"\b(pos system|pos terminal|stopped working|broken|system down|crashes|crashing)\b", combined)
    )
    if pos_or_tech_failure and scores["Technical"] > 0 and scores["Billing"] > 0:
        return {
            "raw_category": "Technical",
            "final_category": "Technical",
            "confidence": "High",
            "source": "rule_subject_description",
            "review_required": False,
            "reason_code": "strong_technical_evidence",
            "scores": scores,
        }

    # Conflict Rule 2: Explicit duplicate/incorrect charge or money back -> Billing
    if re.search(r"\b(charged twice|duplicate charge|double charge|incorrect charge|money back)\b", combined):
        return {
            "raw_category": "Billing",
            "final_category": "Billing",
            "confidence": "High",
            "source": "rule_subject_description",
            "review_required": False,
            "reason_code": "strong_billing_evidence",
            "scores": scores,
        }

    # Conflict Rule 3: Explicit account access / login / password lock -> Account
    if re.search(
        r"\b(forgot my password|forgotten my password|cannot log in|can't log in|log into my account|logging into my.*account|account locked|account is locked)\b",
        combined,
    ):
        return {
            "raw_category": "Account",
            "final_category": "Account",
            "confidence": "High",
            "source": "rule_subject_description",
            "review_required": False,
            "reason_code": "strong_account_evidence",
            "scores": scores,
        }

    ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
    top_intent, top_score = ranked[0]
    second_intent, second_score = ranked[1]

    # Clear winner from text
    if top_score >= 5 and (top_score - second_score) >= 2:
        conf = "High" if top_score >= 6 else "Medium"
        return {
            "raw_category": top_intent,
            "final_category": top_intent,
            "confidence": conf,
            "source": "rule_subject_description",
            "review_required": False,
            "reason_code": f"strong_{top_intent.lower()}_evidence",
            "scores": scores,
        }

    # Tied or close non-zero text scores -> use Ticket Type as tie-breaker if it matches one of top
    if top_score > 0 and (top_score - second_score) < 2:
        mapped_tt = TICKET_TYPE_SUPPORT_MAP.get(str(ticket_type or "").strip())
        if mapped_tt in {top_intent, second_intent}:
            return {
                "raw_category": mapped_tt,
                "final_category": mapped_tt,
                "confidence": "Medium",
                "source": "rule_with_ticket_type_support",
                "review_required": False,
                "reason_code": f"tie_broken_by_ticket_type_{mapped_tt.lower()}",
                "scores": scores,
            }
        pair = "_".join(sorted([top_intent.lower(), second_intent.lower()]))
        return {
            "raw_category": "Needs_Review",
            "final_category": top_intent,
            "confidence": "Low",
            "source": "needs_review",
            "review_required": True,
            "reason_code": f"ambiguous_{pair}",
            "scores": scores,
        }

    # Moderate/weak single signal
    if top_score > 0:
        conf = "Medium" if top_score >= 3 else "Low"
        return {
            "raw_category": top_intent if top_score >= 3 else "Needs_Review",
            "final_category": top_intent,
            "confidence": conf,
            "source": "rule_subject_description" if top_score >= 3 else "needs_review",
            "review_required": top_score < 3,
            "reason_code": f"strong_{top_intent.lower()}_evidence" if top_score >= 3 else "low_evidence",
            "scores": scores,
        }

    # No text signal (e.g., generic "issue/problem" only) -> fallback to Ticket Type, flagged for review
    mapped_tt = TICKET_TYPE_SUPPORT_MAP.get(str(ticket_type or "").strip(), "General")
    return {
        "raw_category": "Needs_Review",
        "final_category": mapped_tt,
        "confidence": "Low",
        "source": "needs_review",
        "review_required": True,
        "reason_code": "generic_issue_without_technical_evidence",
        "scores": scores,
    }
