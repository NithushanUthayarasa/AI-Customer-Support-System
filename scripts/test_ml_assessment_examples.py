"""Inference smoke test for frozen Tasks 3.2-3.4 ML models on two assessment examples."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.data_config import (
    INTENT_MODEL_PATH,
    INTENT_VECTORIZER_PATH,
    PRIORITY_MODEL_PATH,
    PRIORITY_VECTORIZER_PATH,
    SENTIMENT_MODEL_PATH,
    SENTIMENT_VECTORIZER_PATH,
)
from src.ml.text_preprocessing import build_model_text


def _predict_with_score(model: Any, vectorizer: Any, text: str) -> tuple[str, float, str]:
    """Run inference and return (predicted_label, score, score_type)."""
    X = vectorizer.transform([text])
    pred = str(model.predict(X)[0])
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X)[0]
        return pred, float(np.max(probs)), "predict_proba (max_class_probability)"
    margins = model.decision_function(X)[0]
    return pred, float(np.max(margins)), "decision_function (LinearSVC margin; not probability)"


def main() -> None:
    intent_model = joblib.load(INTENT_MODEL_PATH)
    intent_vec = joblib.load(INTENT_VECTORIZER_PATH)

    sent_model = joblib.load(SENTIMENT_MODEL_PATH)
    sent_vec = joblib.load(SENTIMENT_VECTORIZER_PATH)

    prio_model = joblib.load(PRIORITY_MODEL_PATH)
    prio_vec = joblib.load(PRIORITY_VECTORIZER_PATH)

    test_cases = [
        {
            "name": "TEST CASE 1 — PAYMENT COMPLAINT",
            "subject": "Payment complaint",
            "description": "I was charged twice for my subscription, and nobody has responded for three days.",
            "expected": {
                "Intent": "Billing",
                "Sentiment": "Negative",
                "Priority": "High",
            },
        },
        {
            "name": "TEST CASE 2 — POS FAILURE",
            "subject": "POS system failure",
            "description": "Our POS system stopped working and we cannot process any payments.",
            "expected": {
                "Intent": "Technical",
                "Sentiment": "Negative",
                "Priority": "Critical",
            },
        },
    ]

    print("=" * 50)
    print("ML ASSESSMENT SMOKE TEST")
    print("=" * 50)

    for tc in test_cases:
        model_text = build_model_text(tc["subject"], tc["description"])
        i_pred, i_score, i_stype = _predict_with_score(intent_model, intent_vec, model_text)
        s_pred, s_score, s_stype = _predict_with_score(sent_model, sent_vec, model_text)
        p_pred, p_score, p_stype = _predict_with_score(prio_model, prio_vec, model_text)

        print(f"\n{tc['name']}\n")
        print(f"Input:\nSubject: {tc['subject']}\nDescription: {tc['description']}\n")

        for task_name, pred, exp, score, stype, artifact in [
            ("Intent", i_pred, tc["expected"]["Intent"], i_score, i_stype, INTENT_MODEL_PATH.name),
            ("Sentiment", s_pred, tc["expected"]["Sentiment"], s_score, s_stype, SENTIMENT_MODEL_PATH.name),
            ("Priority", p_pred, tc["expected"]["Priority"], p_score, p_stype, PRIORITY_MODEL_PATH.name),
        ]:
            status = "PASS" if pred == exp else "FAIL"
            print(f"{task_name}:")
            print(f"Predicted: {pred}")
            print(f"Expected:  {exp}")
            print(f"Score:     {score:.4f} ({stype})")
            print(f"Artifact:  {artifact}")
            print(f"Result:    {status}\n")

        print("Routing:\nNot implemented yet\n")
        print("Action:\nNot implemented yet\n")
        print("=" * 50)


if __name__ == "__main__":
    main()
