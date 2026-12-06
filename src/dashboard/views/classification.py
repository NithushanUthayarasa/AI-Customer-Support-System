"""Tab 2: Classification Analytics — Offline test benchmarks vs. live counts."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st


def render_classification_tab(
    classification_metrics: dict[str, Any] | None,
    offline_error_msg: str | None,
    summary: dict[str, Any] | None,
) -> None:
    """Render offline ML evaluation metrics alongside live inference distributions."""
    st.subheader("Classification Analytics")
    st.info("Priority is a supporting-only model and is not autonomous. Operational priority is determined by the Decision Engine.")

    st.markdown("#### Offline Held-Out Test Evaluation Metrics (Frozen Models)")
    if classification_metrics is None:
        st.warning(offline_error_msg or "Offline classification evaluation artifacts are unavailable.")
    else:
        rows = []
        for task_key, label in [("intent", "Intent"), ("sentiment", "Sentiment"), ("priority", "Priority (Supporting-Only)")]:
            m = classification_metrics[task_key]
            rows.append(
                {
                    "Task": label,
                    "Model Type": m["model_type"],
                    "Test Rows": m["test_rows"],
                    "Accuracy": f"{m['accuracy']:.4f}",
                    "Macro Precision": f"{m['macro_precision']:.4f}",
                    "Macro Recall": f"{m['macro_recall']:.4f}",
                    "Macro F1": f"{m['macro_f1']:.4f}",
                    "Supporting Only": m["supporting_only"],
                }
            )
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    st.divider()
    st.markdown("#### Live Inference Distributions (Runtime Telemetry)")
    if summary is None:
        st.warning("Live classification counts are unavailable while the backend API is unreachable.")
        return

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("**Intent Counts**")
        st.dataframe(
            pd.DataFrame(list(summary.get("intent_counts", {}).items()), columns=["Intent", "Count"]),
            use_container_width=True,
            hide_index=True,
        )
    with c2:
        st.markdown("**Sentiment Counts**")
        st.dataframe(
            pd.DataFrame(list(summary.get("sentiment_counts", {}).items()), columns=["Sentiment", "Count"]),
            use_container_width=True,
            hide_index=True,
        )
    with c3:
        st.markdown("**ML Priority Counts (Supporting)**")
        st.dataframe(
            pd.DataFrame(list(summary.get("priority_counts", {}).items()), columns=["Priority", "Count"]),
            use_container_width=True,
            hide_index=True,
        )
