"""Tab 4: RAG Analytics — Offline retrieval/generation benchmarks vs. live RAG usage."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st


def render_rag_analytics_tab(
    retrieval_metrics: dict[str, Any] | None,
    generation_metrics: dict[str, Any] | None,
    offline_error_msg: str | None,
    summary: dict[str, Any] | None,
) -> None:
    """Render offline RAG retrieval/generation benchmarks and live RAG telemetry."""
    st.subheader("RAG Analytics")

    st.markdown("#### Offline Retrieval Comparison (Task 4.2H — Frozen 60-Query Benchmark)")
    st.info("TF-IDF is the current production/default retriever. Semantic retrieval (`all-MiniLM-L6-v2` + FAISS) is experimental.")

    if retrieval_metrics is None:
        st.warning(offline_error_msg or "Offline RAG retrieval comparison artifact is unavailable.")
    else:
        tf = retrieval_metrics["tfidf"]
        sem = retrieval_metrics["semantic"]
        comp_rows = [
            {
                "Retriever": "TF-IDF (Production Default)",
                "Recall@1": f"{tf['recall@1']:.4f}",
                "Recall@3": f"{tf['recall@3']:.4f}",
                "Recall@5": f"{tf['recall@5']:.4f}",
                "MRR": f"{tf['mrr']:.4f}",
                "Warm Mean Latency (ms)": f"{tf['latency_ms']['mean_ms']:.4f}",
                "Warm P95 Latency (ms)": f"{tf['latency_ms']['p95_ms']:.4f}",
            },
            {
                "Retriever": "Semantic MiniLM + FAISS (Experimental)",
                "Recall@1": f"{sem['recall@1']:.4f}",
                "Recall@3": f"{sem['recall@3']:.4f}",
                "Recall@5": f"{sem['recall@5']:.4f}",
                "MRR": f"{sem['mrr']:.4f}",
                "Warm Mean Latency (ms)": f"{sem['latency_ms']['mean_ms']:.4f}",
                "Warm P95 Latency (ms)": f"{sem['latency_ms']['p95_ms']:.4f}",
            },
        ]
        st.dataframe(pd.DataFrame(comp_rows), use_container_width=True, hide_index=True)

    st.markdown("#### Offline Held-Out Evidence & Grounded Generation Metrics (`task_4_2e_generation_metrics.json`)")
    if generation_metrics is None:
        st.warning(offline_error_msg or "Offline RAG generation metrics JSON is unavailable.")
    else:
        ev = generation_metrics["evidence_held_out"]
        gen = generation_metrics["generation_held_out"]
        g1, g2, g3, g4, g5 = st.columns(5)
        g1.metric("Gen Test Samples", gen["test_count"])
        g2.metric("Answerable Rate", f"{gen['answerable_response_rate']:.4f}")
        g3.metric("Correct Abstention", f"{gen['correct_abstention_rate']:.4f}")
        g4.metric("Grounded Rate", f"{gen['grounded_response_rate']:.4f}")
        g5.metric("Citation Validity", f"{gen['citation_validity_rate']:.4f}")

        e1, e2, e3, e4, e5 = st.columns(5)
        e1.metric("Required-Fact Cov", f"{gen['required_fact_coverage']:.4f}")
        e2.metric("Citation F1", f"{gen['citation_f1']:.4f}")
        e3.metric("Evidence Acc (n=40)", f"{ev['accuracy']:.4f}")
        e4.metric("False Answer Rate", f"{ev['false_answer_rate']:.4f}")
        e5.metric("False Abstain Rate", f"{ev['false_abstention_rate']:.4f}")

    st.divider()
    st.markdown("#### Live RAG Usage (Runtime Telemetry)")
    if summary is None:
        st.warning("Live RAG telemetry is unavailable while the backend API is unreachable.")
        return

    rag_counts = summary.get("rag_status_counts", {})
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Live RAG Status Counts**")
        if rag_counts:
            st.dataframe(
                pd.DataFrame(sorted(rag_counts.items()), columns=["RAG Status", "Count"]),
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.info("No live RAG calls recorded yet.")
    with c2:
        st.markdown("**Live Cited KB Document Frequency**")
        cit_counts = summary.get("citation_document_counts", {})
        if cit_counts:
            st.dataframe(
                pd.DataFrame(sorted(cit_counts.items()), columns=["Document ID", "Citations"]),
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.info("No live KB citations recorded yet.")
