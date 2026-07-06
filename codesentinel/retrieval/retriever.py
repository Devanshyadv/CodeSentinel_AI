"""
Hybrid retriever combining BM25 (sparse) and FAISS (dense) search via
Reciprocal Rank Fusion (RRF).

Designed to be instantiated once per pipeline run and reused across all
agent queries.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
from loguru import logger

from codesentinel.retrieval.indexer import CodeIndex
from codesentinel.retrieval.parser import CodeChunk


# -- RRF constant (standard value from the original paper) --------------------
_RRF_K = 60


class HybridRetriever:
    """
    Combines BM25 and FAISS search with Reciprocal Rank Fusion.

    Usage::

        index = load_index()
        retriever = HybridRetriever(index, embedding_model)
        results = retriever.retrieve("null pointer dereference in parse_file", k=5)
    """

    def __init__(self, index: CodeIndex, embedding_model_name: str) -> None:
        self._index = index
        self._model_name = embedding_model_name
        self._embed_model = None  # lazy load

    def _get_embed_model(self):
        if self._embed_model is None:
            from sentence_transformers import SentenceTransformer  # noqa: PLC0415
            self._embed_model = SentenceTransformer(self._model_name)
        return self._embed_model

    # -- BM25 search -----------------------------------------------------------

    def _bm25_search(self, query: str, k: int) -> list[tuple[int, float]]:
        """Return (chunk_index, normalised_score) pairs from BM25."""
        import re
        tokens = re.findall(r"[A-Za-z_][A-Za-z0-9_]*", query.lower())
        if not tokens:
            return []
        scores = self._index.bm25_index.get_scores(tokens)
        max_score = float(scores.max()) if scores.max() > 0 else 1.0
        norm_scores = scores / max_score

        top_k_idx = np.argsort(scores)[::-1][:k].tolist()
        return [(int(idx), float(norm_scores[idx])) for idx in top_k_idx]

    # -- FAISS search ----------------------------------------------------------

    def _faiss_search(self, query: str, k: int) -> list[tuple[int, float]]:
        """Return (chunk_index, normalised_score) pairs from FAISS cosine search."""
        model = self._get_embed_model()
        query_vec: np.ndarray = model.encode(
            [query],
            normalize_embeddings=True,
            convert_to_numpy=True,
        ).astype(np.float32)

        # IndexFlatIP with normalised vecs -> cosine similarity in [-1, 1]
        distances, indices = self._index.faiss_index.search(query_vec, k)
        distances = distances[0]
        indices = indices[0]

        # Normalise cosine scores from [-1,1] to [0,1]
        norm_scores = (distances + 1.0) / 2.0

        results = []
        for idx, score in zip(indices.tolist(), norm_scores.tolist()):
            if idx != -1:
                results.append((int(idx), float(score)))
        return results

    # -- RRF fusion ------------------------------------------------------------

    @staticmethod
    def _rrf_score(rank: int) -> float:
        return 1.0 / (rank + _RRF_K)

    def _fuse(
        self,
        bm25_results: list[tuple[int, float]],
        faiss_results: list[tuple[int, float]],
    ) -> list[tuple[int, float]]:
        """
        Apply Reciprocal Rank Fusion to merge two ranked lists.

        Returns a list of (chunk_index, rrf_score) sorted descending.
        """
        rrf: dict[int, float] = {}

        for rank, (idx, _) in enumerate(bm25_results):
            rrf[idx] = rrf.get(idx, 0.0) + self._rrf_score(rank)

        for rank, (idx, _) in enumerate(faiss_results):
            rrf[idx] = rrf.get(idx, 0.0) + self._rrf_score(rank)

        return sorted(rrf.items(), key=lambda x: x[1], reverse=True)

    # -- Public API ------------------------------------------------------------

    def retrieve(self, query: str, k: int = 10) -> list[CodeChunk]:
        """
        Retrieve the top-*k* CodeChunks most relevant to *query*.

        Uses BM25 + FAISS then applies RRF to produce the final ranking.
        """
        if len(self._index) == 0:
            logger.warning("Index is empty -- returning no results.")
            return []

        effective_k = min(k * 2, len(self._index))  # over-fetch before dedup

        bm25_results = self._bm25_search(query, effective_k)
        faiss_results = self._faiss_search(query, effective_k)

        fused = self._fuse(bm25_results, faiss_results)

        seen: set[str] = set()
        chunks: list[CodeChunk] = []
        for idx, _score in fused:
            chunk = self._index.chunks[idx]
            if chunk.chunk_id not in seen:
                seen.add(chunk.chunk_id)
                chunks.append(chunk)
            if len(chunks) >= k:
                break

        logger.debug(f"retrieve('{query[:60]}...') -> {len(chunks)} chunks")
        return chunks

    def retrieve_for_bug(
        self,
        bug_description: str,
        file_context: Optional[str] = None,
        k: int = 8,
    ) -> list[CodeChunk]:
        """
        Convenience wrapper that builds a richer query for bug-oriented retrieval.

        Combines the bug description with optional file context (e.g. function
        signatures from the affected file) to improve recall.
        """
        query_parts = [bug_description]
        if file_context:
            # Append the first 200 chars of file context to bias toward similar code
            query_parts.append(file_context[:200])
        query = " ".join(query_parts)
        return self.retrieve(query, k=k)
