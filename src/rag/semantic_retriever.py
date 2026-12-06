"""Experimental dense semantic retriever using Sentence Transformers + FAISS (Task 4.2G).

This module is an independent experimental retrieval backend alongside the frozen
Task 4.2B TF-IDF baseline (`src/rag/retriever.py`). It requires no external LLM API
or API key.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from src.rag.knowledge_base import DEFAULT_KB_PATH, load_knowledge_base
from src.rag.retriever import build_document_representation, normalize_query
from src.rag.schemas import KBDocument

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_SEMANTIC_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_INDEX_DIR = PROJECT_ROOT / "models" / "rag_faiss"
NORM_EPS = 1e-12


class TextEncoder(Protocol):
    """Protocol for dense text embedding encoders (SentenceTransformer or test mock)."""

    def encode(self, texts: list[str]) -> np.ndarray:
        """Encode a list of texts into a 2D float array of shape (N, D)."""
        ...


class SentenceTransformerEncoder:
    """Lazy-loaded, cached wrapper around sentence_transformers.SentenceTransformer."""

    def __init__(self, model_name: str = DEFAULT_SEMANTIC_MODEL) -> None:
        self.model_name = model_name
        self._model: Any | None = None

    def _get_model(self) -> Any:
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise ImportError(
                    "sentence-transformers is required for SentenceTransformerEncoder. "
                    "Install it with: pip install sentence-transformers"
                ) from exc
            self._model = SentenceTransformer(self.model_name)
        return self._model

    def encode(self, texts: list[str]) -> np.ndarray:
        model = self._get_model()
        vecs = model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
        return np.asarray(vecs, dtype=np.float32)


def _import_faiss(faiss_module: Any | None = None) -> Any:
    if faiss_module is not None:
        return faiss_module
    try:
        import faiss  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "faiss-cpu is required for SemanticRetriever index operations. "
            "Install it with: pip install faiss-cpu"
        ) from exc
    return faiss


def normalize_embeddings(vectors: np.ndarray) -> tuple[np.ndarray, list[int]]:
    """L2-normalize embeddings and return (normalized_valid_float32, valid_row_indices).

    Rows containing NaN/Inf or near-zero L2 norm (<= 1e-12) are safely excluded.
    """
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
        return np.empty((0, 0), dtype=np.float32), []

    valid_indices: list[int] = []
    valid_rows: list[np.ndarray] = []
    for idx in range(arr.shape[0]):
        row = arr[idx]
        if not np.all(np.isfinite(row)):
            continue
        norm = float(np.linalg.norm(row))
        if norm <= NORM_EPS:
            continue
        valid_rows.append((row / norm).astype(np.float32))
        valid_indices.append(idx)

    if not valid_rows:
        return np.empty((0, arr.shape[1]), dtype=np.float32), []
    return np.vstack(valid_rows).astype(np.float32), valid_indices


class SemanticRetriever:
    """Dense semantic retriever backed by Sentence Transformers + FAISS IndexFlatIP."""

    def __init__(
        self,
        kb_path: Path = DEFAULT_KB_PATH,
        model_name: str = DEFAULT_SEMANTIC_MODEL,
        encoder: TextEncoder | None = None,
        faiss_module: Any | None = None,
        auto_build: bool = True,
    ) -> None:
        self.kb_path = Path(kb_path)
        self.model_name = model_name
        self.encoder: TextEncoder = encoder or SentenceTransformerEncoder(model_name=model_name)
        self._faiss_override = faiss_module

        self.documents: list[KBDocument] = load_knowledge_base(self.kb_path)
        self.doc_by_id: dict[str, KBDocument] = {d.document_id: d for d in self.documents}
        self.doc_texts: list[str] = [build_document_representation(d) for d in self.documents]

        self.index: Any | None = None
        self.embedding_dim: int = 0
        self.indexed_document_ids: list[str] = []
        self.excluded_document_ids: list[str] = []
        self.embeddings: np.ndarray | None = None

        if auto_build:
            self.build_index()

    def build_index(self) -> dict[str, Any]:
        """Encode KB documents, L2-normalize valid embeddings, and build FAISS IndexFlatIP."""
        faiss = _import_faiss(self._faiss_override)
        raw_vecs = np.asarray(self.encoder.encode(self.doc_texts), dtype=np.float32)
        if raw_vecs.ndim != 2 or raw_vecs.shape[0] != len(self.documents):
            raise ValueError(
                f"Expected embeddings shape ({len(self.documents)}, D), got {raw_vecs.shape}"
            )

        norm_vecs, valid_indices = normalize_embeddings(raw_vecs)
        if len(valid_indices) == 0:
            raise ValueError("No valid non-zero finite document embeddings were produced.")

        valid_set = set(valid_indices)
        self.indexed_document_ids = [self.documents[i].document_id for i in valid_indices]
        self.excluded_document_ids = [
            self.documents[i].document_id for i in range(len(self.documents)) if i not in valid_set
        ]
        self.embedding_dim = int(norm_vecs.shape[1])
        self.embeddings = norm_vecs

        index = faiss.IndexFlatIP(self.embedding_dim)
        index.add(norm_vecs)
        self.index = index
        return self.get_index_metadata()

    def get_index_metadata(self) -> dict[str, Any]:
        """Return reproducible metadata describing the active FAISS index."""
        return {
            "model_name": self.model_name,
            "embedding_dim": self.embedding_dim,
            "document_count": len(self.indexed_document_ids),
            "indexed_document_ids": list(self.indexed_document_ids),
            "excluded_document_ids": list(self.excluded_document_ids),
            "index_type": "IndexFlatIP",
            "similarity_metric": "cosine_via_normalized_inner_product",
            "kb_path": str(self.kb_path),
        }

    def save_index(self, index_dir: Path = DEFAULT_INDEX_DIR) -> Path:
        """Persist FAISS index and metadata JSON to an ignored local directory."""
        if self.index is None:
            raise RuntimeError("Cannot save index before build_index() or load_index().")
        faiss = _import_faiss(self._faiss_override)
        out_dir = Path(index_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        index_path = out_dir / "index.faiss"
        meta_path = out_dir / "metadata.json"
        faiss.write_index(self.index, str(index_path))
        meta_path.write_text(json.dumps(self.get_index_metadata(), indent=2), encoding="utf-8")
        return out_dir

    def load_index(self, index_dir: Path = DEFAULT_INDEX_DIR) -> dict[str, Any]:
        """Load and strictly validate a saved FAISS index against the current KB & model."""
        faiss = _import_faiss(self._faiss_override)
        in_dir = Path(index_dir)
        index_path = in_dir / "index.faiss"
        meta_path = in_dir / "metadata.json"

        if not index_path.exists() or not meta_path.exists():
            raise FileNotFoundError(
                f"Missing FAISS index or metadata in {in_dir} "
                f"(expected index.faiss and metadata.json)."
            )

        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"Corrupted index metadata JSON in {meta_path}") from exc

        required_keys = {
            "model_name",
            "embedding_dim",
            "document_count",
            "indexed_document_ids",
            "index_type",
        }
        if not required_keys.issubset(meta.keys()):
            raise ValueError(f"Incompatible index metadata: missing {required_keys - set(meta.keys())}")

        if meta["model_name"] != self.model_name:
            raise ValueError(
                f"Model mismatch: index built with '{meta['model_name']}', "
                f"expected '{self.model_name}'."
            )

        index = faiss.read_index(str(index_path))
        if int(index.d) != int(meta["embedding_dim"]):
            raise ValueError(
                f"Embedding dimension mismatch: index.d={index.d}, metadata={meta['embedding_dim']}."
            )
        if int(index.ntotal) != int(meta["document_count"]):
            raise ValueError(
                f"Document count mismatch: index.ntotal={index.ntotal}, metadata={meta['document_count']}."
            )

        loaded_ids = list(meta["indexed_document_ids"])
        if len(loaded_ids) != int(index.ntotal):
            raise ValueError("indexed_document_ids length does not match index.ntotal.")

        current_kb_ids = set(self.doc_by_id.keys())
        if not set(loaded_ids).issubset(current_kb_ids):
            unknown = sorted(set(loaded_ids) - current_kb_ids)
            raise ValueError(f"Index contains unknown KB document IDs: {unknown}")

        excluded_ids = list(meta.get("excluded_document_ids", []))
        if set(loaded_ids) | set(excluded_ids) != current_kb_ids:
            raise ValueError("Loaded index document IDs do not match current knowledge base.")

        self.index = index
        self.embedding_dim = int(meta["embedding_dim"])
        self.indexed_document_ids = loaded_ids
        self.excluded_document_ids = excluded_ids
        return meta

    def _zero_score_fallback(self, top_k: int) -> list[dict[str, Any]]:
        ordered = sorted(self.documents, key=lambda d: d.document_id)[: min(top_k, len(self.documents))]
        return [
            {
                "document_id": d.document_id,
                "title": d.title,
                "domain": d.domain,
                "score": 0.0,
            }
            for d in ordered
        ]

    def retrieve(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        """Retrieve top_k KB documents ranked by (-cosine_score, document_id)."""
        if top_k <= 0:
            raise ValueError(f"top_k must be positive, got {top_k}")
        if self.index is None:
            raise RuntimeError("FAISS index is not initialized. Call build_index() or load_index().")

        norm_q = normalize_query(query)
        if not norm_q:
            return self._zero_score_fallback(top_k)

        q_raw = np.asarray(self.encoder.encode([norm_q]), dtype=np.float32)
        q_norm, valid_q = normalize_embeddings(q_raw)
        if not valid_q or q_norm.shape[1] != self.embedding_dim:
            return self._zero_score_fallback(top_k)

        # Search all indexed documents so deterministic tie-breaking by document_id is exact.
        n_indexed = len(self.indexed_document_ids)
        scores_mat, indices_mat = self.index.search(q_norm, n_indexed)

        scored_docs: list[tuple[float, str, KBDocument]] = []
        for score_val, row_idx in zip(scores_mat[0], indices_mat[0]):
            if int(row_idx) < 0 or int(row_idx) >= n_indexed:
                continue
            doc_id = self.indexed_document_ids[int(row_idx)]
            doc = self.doc_by_id[doc_id]
            rounded_score = round(float(score_val), 6)
            scored_docs.append((rounded_score, doc_id, doc))

        scored_docs.sort(key=lambda item: (-item[0], item[1]))
        top_items = scored_docs[: min(top_k, len(scored_docs))]

        return [
            {
                "document_id": doc.document_id,
                "title": doc.title,
                "domain": doc.domain,
                "score": score,
            }
            for score, _, doc in top_items
        ]
