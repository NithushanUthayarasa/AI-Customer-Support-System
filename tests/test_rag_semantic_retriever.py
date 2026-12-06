"""Unit tests for Task 4.2G: Semantic Retrieval (Sentence Transformers + FAISS)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.rag.pipeline import RAGPipeline
from src.rag.semantic_retriever import (
    DEFAULT_SEMANTIC_MODEL,
    SemanticRetriever,
    normalize_embeddings,
)


class _DeterministicTestEncoder:
    """Lightweight deterministic BoW-projection encoder for offline unit testing."""

    VOCAB = [
        "password",
        "reset",
        "lockout",
        "mfa",
        "duplicate",
        "charge",
        "refund",
        "invoice",
        "pos",
        "terminal",
        "crash",
        "wifi",
        "sync",
        "cancel",
        "upgrade",
        "shipping",
        "activation",
        "enterprise",
        "hours",
        "tie_token",
    ]

    def encode(self, texts: list[str]) -> np.ndarray:
        dim = len(self.VOCAB)
        out = np.zeros((len(texts), dim), dtype=np.float32)
        for row_idx, text in enumerate(texts):
            lower = text.lower()
            for col_idx, term in enumerate(self.VOCAB):
                cnt = lower.count(term)
                if cnt > 0:
                    out[row_idx, col_idx] = float(cnt)
        return out


class _FakeFAISSIndexFlatIP:
    """Deterministic FAISS IndexFlatIP-compatible test double for environments without faiss-cpu."""

    def __init__(self, d: int) -> None:
        self.d = int(d)
        self.ntotal = 0
        self._vectors = np.empty((0, self.d), dtype=np.float32)

    def add(self, vectors: np.ndarray) -> None:
        arr = np.asarray(vectors, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[1] != self.d:
            raise ValueError(f"Expected shape (N, {self.d}), got {arr.shape}")
        self._vectors = arr.copy() if self.ntotal == 0 else np.vstack([self._vectors, arr])
        self.ntotal = int(self._vectors.shape[0])

    def search(self, query_vectors: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        q = np.asarray(query_vectors, dtype=np.float32)
        sims = q @ self._vectors.T
        order = np.argsort(-sims, axis=1, kind="mergesort")[:, :k]
        top_scores = np.take_along_axis(sims, order, axis=1)
        return top_scores.astype(np.float32), order.astype(np.int64)


class _FakeFAISSModule:
    """Minimal faiss module test double supporting IndexFlatIP, write_index, read_index."""

    IndexFlatIP = _FakeFAISSIndexFlatIP

    @staticmethod
    def write_index(index: _FakeFAISSIndexFlatIP, path: str) -> None:
        payload = {
            "d": index.d,
            "ntotal": index.ntotal,
            "vectors": index._vectors.tolist(),
        }
        Path(path).write_text(json.dumps(payload), encoding="utf-8")

    @staticmethod
    def read_index(path: str) -> _FakeFAISSIndexFlatIP:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        idx = _FakeFAISSIndexFlatIP(int(payload["d"]))
        vecs = np.asarray(payload["vectors"], dtype=np.float32)
        if vecs.size > 0:
            idx.add(vecs)
        return idx


def _faiss_or_fake():
    if importlib.util.find_spec("faiss") is not None:
        import faiss  # type: ignore[import-not-found]

        return faiss
    return _FakeFAISSModule()


def test_01_kb_loading_and_embedding_normalization() -> None:
    """1-2. Loads all 18 KB docs and produces L2-normalized float32 embeddings."""
    ret = SemanticRetriever(encoder=_DeterministicTestEncoder(), faiss_module=_faiss_or_fake())
    assert len(ret.documents) == 18
    assert ret.embeddings is not None
    assert ret.embeddings.dtype == np.float32
    assert ret.embedding_dim == len(_DeterministicTestEncoder.VOCAB)
    norms = np.linalg.norm(ret.embeddings, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-5)


def test_02_faiss_index_construction_and_doc_id_mapping() -> None:
    """3-4. FAISS IndexFlatIP built with exact doc count and correct ID mapping."""
    ret = SemanticRetriever(encoder=_DeterministicTestEncoder(), faiss_module=_faiss_or_fake())
    assert ret.index is not None
    assert ret.index.ntotal == 18
    assert ret.index.d == ret.embedding_dim
    assert len(ret.indexed_document_ids) == 18
    assert ret.indexed_document_ids[0] == "KB-ACCT-001"


def test_03_top_k_retrieval_and_cosine_ranking() -> None:
    """5-6. Top-K retrieval returns descending cosine scores and relevant top-1 hit."""
    ret = SemanticRetriever(encoder=_DeterministicTestEncoder(), faiss_module=_faiss_or_fake())
    for k in (1, 3, 5):
        res = ret.retrieve("duplicate subscription charge refund", top_k=k)
        assert len(res) == k
        scores = [r["score"] for r in res]
        assert scores == sorted(scores, reverse=True)
        assert res[0]["document_id"] == "KB-BILL-001"


def test_04_deterministic_tie_breaking() -> None:
    """7. Identical cosine scores break ties deterministically by document_id ascending."""

    class _TieEncoder:
        def encode(self, texts: list[str]) -> np.ndarray:
            # All docs and queries map to the exact same unit vector -> identical 1.0 scores.
            return np.ones((len(texts), 4), dtype=np.float32)

    ret = SemanticRetriever(encoder=_TieEncoder(), faiss_module=_faiss_or_fake())
    res = ret.retrieve("anything", top_k=5)
    assert len(res) == 5
    assert all(r["score"] == 1.0 for r in res)
    assert [r["document_id"] for r in res] == sorted([r["document_id"] for r in res])


def test_05_empty_and_whitespace_queries() -> None:
    """8. Empty and whitespace-only queries return deterministic 0.0 fallback."""
    ret = SemanticRetriever(encoder=_DeterministicTestEncoder(), faiss_module=_faiss_or_fake())
    for bad_q in ("", "   \t\n  "):
        res = ret.retrieve(bad_q, top_k=4)
        assert len(res) == 4
        assert all(r["score"] == 0.0 for r in res)
        assert [r["document_id"] for r in res] == sorted([r["document_id"] for r in res])


def test_06_invalid_embeddings_excluded_safely() -> None:
    """9. Zero-norm and NaN/Inf document embeddings are excluded without crashing."""

    class _BadRowEncoder(_DeterministicTestEncoder):
        def encode(self, texts: list[str]) -> np.ndarray:
            arr = super().encode(texts)
            if len(texts) > 2:
                arr[0] = 0.0  # zero-norm
                arr[1, 0] = np.nan  # NaN
            return arr

    ret = SemanticRetriever(encoder=_BadRowEncoder(), faiss_module=_faiss_or_fake())
    assert len(ret.excluded_document_ids) == 2
    assert len(ret.indexed_document_ids) == 16
    assert ret.index.ntotal == 16

    # Also test normalize_embeddings directly
    vecs, valid = normalize_embeddings(np.array([[0.0, 0.0], [np.inf, 1.0], [3.0, 4.0]], dtype=np.float32))
    assert valid == [2]
    assert np.allclose(vecs[0], [0.6, 0.8], atol=1e-5)


def test_07_index_save_and_load_consistency(tmp_path: Path) -> None:
    """11. Saved FAISS index + metadata reloads cleanly and produces identical rankings."""
    faiss_mod = _faiss_or_fake()
    ret1 = SemanticRetriever(encoder=_DeterministicTestEncoder(), faiss_module=faiss_mod)
    ret1.save_index(tmp_path)

    ret2 = SemanticRetriever(
        encoder=_DeterministicTestEncoder(),
        faiss_module=faiss_mod,
        auto_build=False,
    )
    meta = ret2.load_index(tmp_path)
    assert meta["model_name"] == DEFAULT_SEMANTIC_MODEL
    assert meta["document_count"] == 18

    q = "pos terminal payment outage"
    assert ret1.retrieve(q, top_k=5) == ret2.retrieve(q, top_k=5)


def test_08_missing_or_incompatible_index_fails_clearly(tmp_path: Path) -> None:
    """10. Missing, corrupted, or mismatched index raises clear errors."""
    faiss_mod = _faiss_or_fake()
    ret = SemanticRetriever(encoder=_DeterministicTestEncoder(), faiss_module=faiss_mod)
    ret.save_index(tmp_path)

    # Missing directory
    empty_dir = tmp_path / "missing"
    with pytest.raises(FileNotFoundError):
        ret.load_index(empty_dir)

    # Model mismatch
    ret_other = SemanticRetriever(
        model_name="other/model",
        encoder=_DeterministicTestEncoder(),
        faiss_module=faiss_mod,
        auto_build=False,
    )
    with pytest.raises(ValueError, match="Model mismatch"):
        ret_other.load_index(tmp_path)

    # Corrupted metadata
    (tmp_path / "metadata.json").write_text("{bad json", encoding="utf-8")
    with pytest.raises(ValueError, match="Corrupted"):
        ret.load_index(tmp_path)


def test_09_unknown_query_and_pipeline_compatibility() -> None:
    """12. Pipeline compatibility: SemanticRetriever works with frozen EvidenceAssessor + GroundedGenerator."""
    sem_ret = SemanticRetriever(encoder=_DeterministicTestEncoder(), faiss_module=_faiss_or_fake())
    pipeline = RAGPipeline(retriever=sem_ret)

    # Unsupported query must abstain or escalate cleanly with zero citations
    unsup = pipeline.resolve("Can I pay annual Enterprise invoices with cryptocurrency?")
    assert unsup.status in {"ABSTAINED", "ESCALATED"}
    assert unsup.citations == []

    # Out-of-scope query must abstain cleanly with zero citations
    oos = pipeline.resolve("quantum flux capacitor warranty")
    assert oos.status == "ABSTAINED"
    assert oos.citations == []

    # Answerable query returns grounded answer + verifiable citation
    ans = pipeline.resolve("How do I reset a forgotten password?")
    assert ans.status == "ANSWERED"
    assert "KB-ACCT-001" in ans.used_document_ids
    assert len(ans.citations) >= 1


def _real_semantic_stack_available() -> bool:
    return (
        importlib.util.find_spec("sentence_transformers") is not None
        and importlib.util.find_spec("faiss") is not None
    )


@pytest.mark.skipif(
    not _real_semantic_stack_available(),
    reason="sentence-transformers and faiss-cpu not installed in local environment",
)
def test_10_optional_local_sentence_transformer_integration() -> None:
    """Optional integration test when sentence-transformers + faiss-cpu are installed locally."""
    ret = SemanticRetriever(model_name=DEFAULT_SEMANTIC_MODEL)
    res = ret.retrieve("How long does a password reset link remain valid?", top_k=3)
    assert len(res) == 3
    assert res[0]["score"] > 0.0
