"""
retrieval.py
------------
Hybrid retrieval pipeline consisting of three sequential stages:

Stage 1 – Dense retrieval (FAISS / intfloat/e5-large)
Stage 2 – Sparse retrieval (BM25Okapi)
Stage 3 – Reciprocal Rank Fusion (RRF) merge
Stage 4 – Cross-Encoder re-ranking (ms-marco-MiniLM-L-6-v2)

RRF formula
~~~~~~~~~~~
For a document *d* appearing in ranked list *r*:

    RRF(d) = Σ_r  1 / (k + rank_r(d))

where ``k`` is the smoothing constant (``settings.rrf_k_constant``, default 60)
and ``rank_r(d)`` is the 1-based position of *d* in list *r*.  Documents absent
from a list are assigned ``rank = ∞`` (contributing 0).

The deterministic merge ensures identical queries always produce identical
result orderings, satisfying the project's determinism requirement.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, List, Tuple

from sentence_transformers import CrossEncoder

from src.config import settings
from src.ingestion import Chunk
from src.vector_store import VectorStore

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Data transfer object
# ─────────────────────────────────────────────────────────────────────────────


@dataclass
class RetrievedPassage:
    """A ranked, re-scored passage returned by the full retrieval pipeline."""

    chunk: Chunk
    rrf_score: float
    rerank_score: float
    dense_rank: int
    sparse_rank: int


# ─────────────────────────────────────────────────────────────────────────────
# HybridRetriever
# ─────────────────────────────────────────────────────────────────────────────


class HybridRetriever:
    """
    Orchestrates dense + sparse retrieval, deterministic RRF merge, and
    Cross-Encoder re-ranking into a single callable interface.

    Parameters
    ----------
    vector_store:
        A fully built (or loaded) :class:`~src.vector_store.VectorStore`.
    """

    def __init__(self, vector_store: VectorStore) -> None:
        self._store = vector_store
        self._reranker: CrossEncoder | None = None

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #

    def retrieve(
        self,
        query: str,
        top_k_dense: int | None = None,
        top_k_sparse: int | None = None,
        top_k_final: int | None = None,
    ) -> List[RetrievedPassage]:
        """
        Full retrieval pipeline for a single query.

        Parameters
        ----------
        query:
            Natural language question.
        top_k_dense:
            Override for ``settings.retrieval_top_k_dense``.
        top_k_sparse:
            Override for ``settings.retrieval_top_k_sparse``.
        top_k_final:
            Override for ``settings.retrieval_top_k_rerank``.

        Returns
        -------
        List[RetrievedPassage]
            Re-ranked passages ordered by descending ``rerank_score``.
        """
        k_dense = top_k_dense or settings.retrieval_top_k_dense
        k_sparse = top_k_sparse or settings.retrieval_top_k_sparse
        k_final = top_k_final or settings.retrieval_top_k_rerank

        # ── Stage 1: dense ──
        dense_hits: List[Tuple[Chunk, float]] = self._store.search_dense(
            query, k=k_dense
        )
        logger.debug("Dense hits: %d", len(dense_hits))

        # ── Stage 2: sparse ──
        sparse_hits: List[Tuple[Chunk, float]] = self._store.search_sparse(
            query, k=k_sparse
        )
        logger.debug("Sparse hits: %d", len(sparse_hits))

        # ── Stage 3: RRF merge ──
        rrf_ranked: List[Tuple[Chunk, float, int, int]] = self._reciprocal_rank_fusion(
            dense_hits, sparse_hits
        )

        # ── Stage 4: Cross-Encoder re-ranking ──
        reranked: List[RetrievedPassage] = self._rerank(query, rrf_ranked, k_final)

        return reranked

    # ------------------------------------------------------------------ #
    # Stage 3 – Reciprocal Rank Fusion
    # ------------------------------------------------------------------ #

    @staticmethod
    def _reciprocal_rank_fusion(
        dense_hits: List[Tuple[Chunk, float]],
        sparse_hits: List[Tuple[Chunk, float]],
    ) -> List[Tuple[Chunk, float, int, int]]:
        """
        Merge two ranked lists via Reciprocal Rank Fusion.

        Returns a list of (chunk, rrf_score, dense_rank, sparse_rank) tuples
        sorted by descending RRF score.  Ties broken deterministically by
        chunk_id (ascending).
        """
        k: int = settings.rrf_k_constant

        # Build rank lookup tables  {chunk_id → 1-based rank}
        dense_rank_map: Dict[int, int] = {
            c.chunk_id: rank + 1 for rank, (c, _) in enumerate(dense_hits)
        }
        sparse_rank_map: Dict[int, int] = {
            c.chunk_id: rank + 1 for rank, (c, _) in enumerate(sparse_hits)
        }

        # Union of all seen chunks
        all_chunks: Dict[int, Chunk] = {}
        for c, _ in dense_hits:
            all_chunks[c.chunk_id] = c
        for c, _ in sparse_hits:
            all_chunks[c.chunk_id] = c

        scored: List[Tuple[Chunk, float, int, int]] = []
        for chunk_id, chunk in all_chunks.items():
            d_rank = dense_rank_map.get(chunk_id, 10_000)
            s_rank = sparse_rank_map.get(chunk_id, 10_000)
            rrf_score = 1.0 / (k + d_rank) + 1.0 / (k + s_rank)
            scored.append((chunk, rrf_score, d_rank, s_rank))

        # Sort: primary = rrf_score DESC, secondary = chunk_id ASC (determinism)
        scored.sort(key=lambda x: (-x[1], x[0].chunk_id))
        return scored

    # ------------------------------------------------------------------ #
    # Stage 4 – Cross-Encoder re-ranking
    # ------------------------------------------------------------------ #

    def _get_reranker(self) -> CrossEncoder:
        if self._reranker is None:
            logger.info(
                "Loading Cross-Encoder: %s …", settings.reranker_model_name
            )
            self._reranker = CrossEncoder(
                settings.reranker_model_name,
                max_length=512,
            )
        return self._reranker

    def _rerank(
        self,
        query: str,
        candidates: List[Tuple[Chunk, float, int, int]],
        top_k: int,
    ) -> List[RetrievedPassage]:
        """
        Score each (query, passage) pair with the Cross-Encoder and return
        the top-*k* passages ordered by descending rerank_score.
        """
        reranker = self._get_reranker()

        pairs: List[Tuple[str, str]] = [(query, c.text) for c, *_ in candidates]
        scores: list[float] = reranker.predict(
            pairs,
            batch_size=settings.reranker_batch_size,
            show_progress_bar=False,
        ).tolist()

        passages: List[RetrievedPassage] = [
            RetrievedPassage(
                chunk=c,
                rrf_score=rrf_s,
                rerank_score=float(score),
                dense_rank=d_rank,
                sparse_rank=s_rank,
            )
            for (c, rrf_s, d_rank, s_rank), score in zip(candidates, scores)
        ]

        # Sort by rerank_score DESC, chunk_id ASC (tie-break determinism)
        passages.sort(key=lambda p: (-p.rerank_score, p.chunk.chunk_id))
        return passages[:top_k]

    def unload_reranker(self) -> None:
        """Release the Cross-Encoder from memory."""
        import gc

        if self._reranker is not None:
            del self._reranker
            self._reranker = None
            gc.collect()
            logger.info("Cross-Encoder unloaded.")
