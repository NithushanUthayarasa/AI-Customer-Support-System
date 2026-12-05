"""Deterministic business rules, paraphrase-robust signal detectors, and precedence logic."""

from __future__ import annotations

import re

CRITICAL_OUTAGE_PATTERNS: list[tuple[str, str]] = [
    (
        r"\b(pos|checkout\s+terminals?|card\s+terminals?|payment\s+terminals?|payment\s+machines?|checkout\s+system|payment\s+system)\b.*\b(stopped working|broken|down|not working|fail|failing|unavailable)\b",
        "Payment terminal/system outage detected",
    ),
    (
        r"\b(checkout\s+system\s+failure|payment\s+system\s+failure|payment\s+processing\s+failure|critical\s+system\s+failure)\b",
        "Critical payment/system failure reported",
    ),
    (
        r"\b(cannot|can't|unable to)\s+(process|complete)\s+(any\s+)?(payments?|purchases?)\b|\bcustomers?\s+(cannot|can't|unable to)\s+(pay|complete\s+(?:payments?|purchases?))\b",
        "Payment processing blocked",
    ),
    (
        r"\b(card\s+payments?\s+(?:failing|not\s+processing)|payments?\s+stopped\s+working|terminals?\s+stopped\s+working|terminals?\s+are\s+down|checkout\s+is\s+down|payment\s+processing\s+(?:is\s+)?(?:down|unavailable|stopped))\b",
        "Payment processing unavailable",
    ),
    (
        r"\bwidespread\s+(?:service\s+)?outage\b|\bsystem\s+(?:is\s+)?completely\s+down\b",
        "Widespread system outage",
    ),
]

FINANCIAL_RISK_PATTERNS: list[tuple[str, str]] = [
    (
        r"\b(charged twice|billed twice|billed two times|charged two times|double charged|duplicate charge|duplicate payment|duplicate transaction|same transaction twice|two identical transactions|payment appears twice|transaction appears twice|charged more than once|billed more than once|multiple charges|subscription charged twice|subscription duplicate charge)\b",
        "Duplicate charge/transaction detected",
    ),
    (
        r"\b((?:do not|don't)\s+recognize\s+this\s+(?:transaction|payment|charge)|unauthorized\s+(?:transaction|payment|charge|billing)|unknown\s+transaction|unfamiliar\s+transaction|(?:transaction|payment|charge)\s+i\s+did\s+not\s+make)\b",
        "Unrecognized or unauthorized financial transaction detected",
    ),
    (
        r"\b(unexpected\s+(?:billing\s+)?charge|unrecognized\s+charge|incorrect\s+charge|wrong\s+charge|billing\s+dispute|disputed\s+(?:transaction|payment)|overcharged|(?:charged|billed)\s+the\s+wrong\s+amount)\b",
        "Billing error or disputed charge detected",
    ),
]

PROLONGED_UNRESOLVED_PATTERNS: list[tuple[str, str]] = [
    (
        r"\b(nobody\s+has\s+responded|no\s+(?:useful\s+)?response\b.*\bdays?\b|(?:for|several|\d+|three|3)\s+days?\s+ago\b.*\bno\s+(?:useful\s+)?response|for\s+(?:three|3|\d+)\s+days?\b)\b",
        "Prolonged lack of response reported",
    ),
    (
        r"\b(unresolved\s+for|still\s+waiting\b.*\b(?:days?|resolve|assistance|help))\b",
        "Prolonged unresolved complaint",
    ),
    (
        r"\b(multiple\s+failed\s+attempts|repeated\s+failure)\b",
        "Repeated failure reported",
    ),
]

SERVICE_CANCELLATION_PATTERNS: list[tuple[str, str]] = [
    (
        r"\b(cancel\s+(?:my|the)\s+(?:service|subscription)|cancel\s+subscription|terminate\s+(?:my|the)\s+(?:service|subscription)|stop\s+my\s+(?:service|subscription)|discontinue\s+(?:my|the)\s+(?:service|subscription)|i\s+(?:want|would\s+like)\s+to\s+(?:cancel|end)\s+(?:my\s+)?(?:service|subscription)?|no\s+longer\s+(?:need|require)\s+the\s+(?:service|subscription))\b",
        "Explicit service/subscription cancellation request",
    ),
]

GENERAL_INFO_PATTERNS: list[tuple[str, str]] = [
    (
        r"\b(product\s+information|product\s+details|product\s+recommendation|which\s+product\s+should\s+i\s+(?:buy|choose)|what\s+product\s+is\s+best\s+for\s+me|which\s+option\s+(?:is|would\s+be)\s+(?:suitable|best)\s+for\s+my\s+(?:needs|requirements)|can\s+you\s+recommend\s+a\s+product|information\s+about\s+(?:a|the)\s+product|tell\s+me\s+(?:more\s+)?about\s+this\s+product|more\s+(?:information|details)\s+about\s+(?:this|the)\s+product|details\s+of\s+this\s+product|help\s+me\s+choose\s+a\s+product|which\s+product\s+would\s+suit\s+me)\b",
        "Informational product or recommendation inquiry",
    ),
]

TECHNICAL_FAILURE_GUARD_RE = re.compile(
    r"\b(stopped working|not working|doesn't work|does not work|won't start|won't open|crash|crashes|crashing|broken|error|bug|outage|fail|failed|failing)\b"
)

SECONDARY_INTENT_PATTERNS: dict[str, list[str]] = {
    "Billing": [
        r"\b(charged twice|billed twice|double charged|duplicate charge|duplicate payment|duplicate transaction|two identical transactions|payment appears twice)\b",
        r"\b(recognize\s+this\s+(?:transaction|payment|charge)|unauthorized\s+(?:transaction|payment|charge)|unexpected\s+(?:billing\s+)?charge)\b",
        r"\b(refund|invoice|billing)\b",
    ],
    "Technical": [r"\bpos\b", r"\bcrash", r"\bstopped working\b", r"\berror\b", r"\bbug\b", r"\bnetwork\b"],
    "Account": [
        r"\b(cannot|can't|unable to)\s+(?:access|sign\s+in|log\s+in)\b",
        r"\b(locked\s+out\s+of\s+my\s+account|account\s+(?:is\s+)?locked|locked\s+account)\b",
        r"\b(account\s+access\s+(?:problem|issue)|account\s+problem|login\s+(?:problem|issue)|password\s+problem|forgot\s+my\s+password|forgotten\s+password)\b",
    ],
    "Service": [
        r"\b(cancel|terminate|stop|discontinue)\s+(?:my|the)\s+(?:service|subscription)\b",
        r"\bdelivery\b",
        r"\bservice\s+activation\b",
    ],
}


def normalize_rule_text(subject: str, description: str) -> str:
    """Normalize intake text deterministically for rule evaluation."""
    combined = f"{subject or ''} {description or ''}".lower()
    return re.sub(r"\s+", " ", combined).strip()


def match_rule_patterns(text: str, patterns: list[tuple[str, str]]) -> list[str]:
    """Return all unique matched rule explanations in deterministic order."""
    reasons: list[str] = []
    for pattern, reason in patterns:
        if re.search(pattern, text) and reason not in reasons:
            reasons.append(reason)
    return reasons


def detect_secondary_intents(text: str, primary_intent: str) -> list[str]:
    """Detect additional co-occurring intent signals for multi-complaint tickets."""
    found: list[str] = []
    for intent_name, patterns in SECONDARY_INTENT_PATTERNS.items():
        if intent_name == primary_intent:
            continue
        if any(re.search(p, text) for p in patterns):
            found.append(intent_name)
    return found
