"""Deterministic, intake-text-only sentiment rules with courtesy, negation, and conflict handling."""

from __future__ import annotations

import re
import unicodedata
from typing import Any

# Strong negative emotional or severe failure signals
STRONG_NEGATIVE_PATTERNS: list[tuple[str, int]] = [
    (r"\bextremely frustrated\b", 5),
    (r"\bvery angry\b", 5),
    (r"\bcompletely broken\b", 5),
    (r"\bmultiple failed attempts\b", 5),
    (r"\bcannot make payment\b|\bcannot process.*payment\b|\bunable to make payment\b", 4),
    (r"\bunable to access.*account\b|\baccount is locked\b|\bcannot access\b", 4),
    (r"\bcharged twice\b|\bduplicate charge\b|\bincorrect charge\b|\bwrong charge\b|\bovercharged\b|\bpayment failed\b", 4),
    (r"\bfrustrated\b|\bfrustrating\b|\bdisappointed\b|\bunhappy\b|\bangry\b|\bupset\b", 4),
    (r"\bterrible\b|\bawful\b|\bhorrible\b|\bunacceptable\b", 4),
    (r"\bstopped working\b|\bdoesn't work\b|\bdoes not work\b|\bnot functioning properly\b", 4),
    (r"\bcrashed\b|\bcrashes\b|\bcrash\b|\bdata loss\b|\blost all the data\b", 4),
    (r"\bfails to connect\b|\bfailed to connect\b|\bdisconnecting intermittently\b", 3),
    (r"\bfailed\b|\bfailure\b|\bbroken\b|\bunable to use\b|\bflickering\b", 3),
    (r"\bnot happy\b|\bnot satisfied\b|\bnot fixed\b|\bstill not fixed\b|\bnot resolved\b", 4),
]

# Moderate negative signals (non-generic failure/delay/error words)
MODERATE_NEGATIVE_PATTERNS: list[tuple[str, int]] = [
    (r"\bnot working\b", 2),
    (r"\bcannot\b|\bcan't\b|\bunable to\b|\bunable\b", 2),
    (r"\bunexpected errors\b|\berror preventing\b|\berror\b", 2),
    (r"\bdelayed\b|\bdelay\b", 2),
    (r"\blost\b|\bmissing\b", 2),
    (r"\bproblem continues\b|\bissue continues\b", 3),
    (r"\bforgotten my password\b|\bforgot my password\b", 2),
]

# Genuine Positive signals (satisfaction or confirmed resolution; NOT standalone courtesy)
GENUINE_POSITIVE_PATTERNS: list[tuple[str, int]] = [
    (r"\bthank you for resolving\b|\bthanks for resolving\b|\bthank you for fixing\b", 5),
    (r"\bworking perfectly\b|\bworking now\b|\bissue is fixed\b|\bproblem is fixed\b", 5),
    (r"\bresolved\b|\bfixed\b|\bsuccessful\b|\bgood experience\b", 4),
    (r"\bsatisfied\b|\bhappy\b|\bexcellent\b|\bgreat\b|\bhelpful\b|\bawesome\b|\blove it\b", 3),
]

# Courtesy-only expressions: zero standalone Positive weight unless paired with genuine satisfaction/resolution
COURTESY_PATTERNS: list[tuple[str, int]] = [
    (r"\bthank you\b|\bthanks\b|\bappreciate\b", 1),
]

# Neutralize negated negative expressions BEFORE scoring negative patterns
NEUTRALIZED_NEGATION_PATTERNS: list[str] = [
    r"\bno problem\b",
    r"\bno issues\b",
    r"\bno issue\b",
    r"\bnot disappointed\b",
    r"\bnot unhappy\b",
    r"\bnot angry\b",
    r"\bnot frustrated\b",
    r"\bnot upset\b",
]

# Informational / neutral request cues
NEUTRAL_INFO_PATTERNS: list[str] = [
    r"\bwhat features\b",
    r"\bcan you tell me more\b",
    r"\bcan you explain\b",
    r"\bwhich product is recommended\b",
    r"\bbusiness hours\b",
    r"\bgeneral information\b",
    r"\bproduct recommendation\b",
    r"\bhow can i\b|\bwhat steps\b|\bwhat should i do\b",
]


def normalize_sentiment_text(text: Any) -> str:
    """Normalize text safely without stripping sentiment or negation words."""
    if text is None or (isinstance(text, float) and text != text):
        return ""
    cleaned = unicodedata.normalize("NFKC", str(text)).lower()
    cleaned = re.sub(r"[\r\n\t]+", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def combine_sentiment_text(subject: Any, description: Any) -> tuple[str, str, str]:
    """Return normalized (subject, description, combined_text)."""
    subj_norm = normalize_sentiment_text(subject)
    desc_norm = normalize_sentiment_text(description)
    combined = f"{subj_norm} {desc_norm}".strip()
    return subj_norm, desc_norm, combined


def _mask_neutralized_negations(text: str) -> str:
    """Replace negated negative phrases (e.g. 'no problem', 'not disappointed') so they don't score Negative."""
    masked = text
    for pattern in NEUTRALIZED_NEGATION_PATTERNS:
        masked = re.sub(pattern, " ", masked)
    return re.sub(r"\s+", " ", masked).strip()


def _score_sentiment_patterns(
    subject_norm: str,
    desc_norm: str,
    patterns: list[tuple[str, int]],
) -> tuple[int, list[str]]:
    """Score weighted patterns with Subject receiving a 1.5x boost."""
    score = 0
    hits: list[str] = []
    for pattern, weight in patterns:
        if re.search(pattern, subject_norm):
            score += int(round(weight * 1.5))
            hits.append(f"subj:{pattern}")
        if re.search(pattern, desc_norm):
            score += weight
            hits.append(f"desc:{pattern}")
    return score, hits


def classify_intake_sentiment(subject: Any, description: Any) -> dict[str, Any]:
    """Classify intake-time sentiment into Positive, Neutral, or Negative with confidence and reason."""
    subj_norm, desc_norm, combined = combine_sentiment_text(subject, description)

    if not combined:
        return {
            "sentiment_label": "Neutral",
            "sentiment_confidence": "Low",
            "sentiment_reason": "insufficient_evidence",
            "sentiment_source": "rule_subject_description",
            "neg_score": 0,
            "pos_score": 0,
        }

    subj_masked = _mask_neutralized_negations(subj_norm)
    desc_masked = _mask_neutralized_negations(desc_norm)
    combined_masked = f"{subj_masked} {desc_masked}".strip()

    strong_neg_score, strong_neg_hits = _score_sentiment_patterns(
        subj_masked, desc_masked, STRONG_NEGATIVE_PATTERNS
    )
    mod_neg_score, mod_neg_hits = _score_sentiment_patterns(
        subj_masked, desc_masked, MODERATE_NEGATIVE_PATTERNS
    )
    neg_score = strong_neg_score + mod_neg_score

    # Mask "not fixed" / "not resolved" / "not happy" before scoring positive patterns
    subj_pos_safe = re.sub(r"\bnot\s+(fixed|resolved|happy|satisfied|helpful|great)\b", " ", subj_masked)
    desc_pos_safe = re.sub(r"\bnot\s+(fixed|resolved|happy|satisfied|helpful|great)\b", " ", desc_masked)
    genuine_pos_score, pos_hits = _score_sentiment_patterns(
        subj_pos_safe, desc_pos_safe, GENUINE_POSITIVE_PATTERNS
    )
    courtesy_score, _ = _score_sentiment_patterns(subj_pos_safe, desc_pos_safe, COURTESY_PATTERNS)

    # Courtesy only contributes if genuine positive satisfaction/resolution is also present
    pos_score = genuine_pos_score + (courtesy_score if genuine_pos_score > 0 else 0)

    has_contrast_clause = bool(re.search(r"\b(but|however|still|yet)\b", combined_masked))
    has_neutral_info = any(re.search(p, combined_masked) for p in NEUTRAL_INFO_PATTERNS)

    # 1. Mixed sentiment: genuine positive + negative signals
    if pos_score > 0 and neg_score > 0:
        if has_contrast_clause or neg_score >= pos_score:
            conf = "High" if neg_score >= 6 else "Medium"
            return {
                "sentiment_label": "Negative",
                "sentiment_confidence": conf,
                "sentiment_reason": "mixed_negative_dominant",
                "sentiment_source": "rule_subject_description",
                "neg_score": neg_score,
                "pos_score": pos_score,
            }
        if pos_score >= neg_score + 3 and strong_neg_score == 0:
            return {
                "sentiment_label": "Positive",
                "sentiment_confidence": "Medium",
                "sentiment_reason": "mixed_positive_dominant",
                "sentiment_source": "rule_subject_description",
                "neg_score": neg_score,
                "pos_score": pos_score,
            }
        return {
            "sentiment_label": "Neutral",
            "sentiment_confidence": "Low",
            "sentiment_reason": "conflicting_signals",
            "sentiment_source": "rule_subject_description",
            "neg_score": neg_score,
            "pos_score": pos_score,
        }

    # 2. Mixed courtesy ("thank you"/"appreciate") + negative signals with contrast or unresolved failure
    if courtesy_score > 0 and neg_score > 0:
        reason = "mixed_negative_dominant" if has_contrast_clause else (
            "strong_negative" if strong_neg_score >= 4 else "moderate_negative"
        )
        conf = "High" if strong_neg_score >= 6 else ("Medium" if neg_score >= 3 else "Low")
        return {
            "sentiment_label": "Negative",
            "sentiment_confidence": conf,
            "sentiment_reason": reason,
            "sentiment_source": "rule_subject_description",
            "neg_score": neg_score,
            "pos_score": 0,
        }

    # 3. Pure Negative
    if neg_score > 0 and pos_score == 0:
        if strong_neg_score >= 6 or (strong_neg_score >= 4 and len(strong_neg_hits) + len(mod_neg_hits) >= 2):
            return {
                "sentiment_label": "Negative",
                "sentiment_confidence": "High",
                "sentiment_reason": "strong_negative",
                "sentiment_source": "rule_subject_description",
                "neg_score": neg_score,
                "pos_score": 0,
            }
        if strong_neg_score >= 3 or mod_neg_score >= 3:
            return {
                "sentiment_label": "Negative",
                "sentiment_confidence": "Medium",
                "sentiment_reason": "moderate_negative",
                "sentiment_source": "rule_subject_description",
                "neg_score": neg_score,
                "pos_score": 0,
            }
        return {
            "sentiment_label": "Negative",
            "sentiment_confidence": "Low",
            "sentiment_reason": "moderate_negative",
            "sentiment_source": "rule_subject_description",
            "neg_score": neg_score,
            "pos_score": 0,
        }

    # 4. Pure Genuine Positive
    if pos_score > 0 and neg_score == 0:
        conf = "High" if pos_score >= 6 or len(pos_hits) >= 2 else "Medium"
        return {
            "sentiment_label": "Positive",
            "sentiment_confidence": conf,
            "sentiment_reason": "positive_feedback",
            "sentiment_source": "rule_subject_description",
            "neg_score": 0,
            "pos_score": pos_score,
        }

    # 5. Neutral (informational or courtesy-only without satisfaction/failure)
    if has_neutral_info:
        return {
            "sentiment_label": "Neutral",
            "sentiment_confidence": "Medium",
            "sentiment_reason": "neutral_request",
            "sentiment_source": "rule_subject_description",
            "neg_score": 0,
            "pos_score": 0,
        }

    return {
        "sentiment_label": "Neutral",
        "sentiment_confidence": "Low",
        "sentiment_reason": "no_strong_polarity",
        "sentiment_source": "rule_subject_description",
        "neg_score": 0,
        "pos_score": 0,
    }
