"""Deterministic TF-IDF + cosine similarity retriever over the frozen Task 4.2A KB."""

from __future__ import annotations

import re
import unicodedata
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

from src.rag.knowledge_base import DEFAULT_KB_PATH, load_knowledge_base
from src.rag.schemas import KBDocument


def normalize_query(text: Any) -> str:
    """Normalize query/document text deterministically while preserving negations."""
    if text is None or (isinstance(text, float) and text != text):
        return ""
    cleaned = unicodedata.normalize("NFKC", str(text)).lower()
    cleaned = re.sub(r"[\r\n\t]+", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def build_document_representation(doc: KBDocument) -> str:
    """Combine title, summary, content, and keywords for lexical retrieval."""
    kw_text = " ".join(doc.keywords)
    raw = f"{doc.title} {doc.summary} {doc.content} {kw_text}"
    return normalize_query(raw)


class TFIDFRetriever:
    """Deterministic TF-IDF + cosine similarity retriever with tie-breaking."""

    def __init__(self, kb_path: Path = DEFAULT_KB_PATH) -> None:
        self.kb_path = Path(kb_path)
        self.documents: list[KBDocument] = load_knowledge_base(self.kb_path)
        self.doc_texts: list[str] = [build_document_representation(d) for d in self.documents]
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            sublinear_tf=True,
            min_df=1,
        )
        self.doc_matrix = self.vectorizer.fit_transform(self.doc_texts)

    def retrieve(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        """Retrieve top_k KB documents ranked by (-score, document_id)."""
        if top_k <= 0:
            raise ValueError(f"top_k must be positive, got {top_k}")

        norm_q = normalize_query(query)
        if not norm_q:
            scores = np.zeros(len(self.documents), dtype=float)
        else:
            q_vec = self.vectorizer.transform([norm_q])
            scores = linear_kernel(q_vec, self.doc_matrix).ravel()

        ranked_indices = sorted(
            range(len(self.documents)),
            key=lambda idx: (-float(scores[idx]), self.documents[idx].document_id),
        )[: min(top_k, len(self.documents))]

        return [
            {
                "document_id": self.documents[idx].document_id,
                "title": self.documents[idx].title,
                "domain": self.documents[idx].domain,
                "score": round(float(scores[idx]), 6),
            }
            for idx in ranked_indices
        ]
