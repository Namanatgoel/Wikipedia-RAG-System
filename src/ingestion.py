"""
ingestion.py
------------
Document ingestion and semantic chunking pipeline for the Wikipedia RAG system.

Pipeline
~~~~~~~~
    raw plaintext → normalise → sentence-split → semantic-threshold chunker
                                                  (groups sentences until the
                                                   embedding cosine variance
                                                   exceeds a configurable cap)

The chunker is *semantic* rather than character-count-only: it measures the
cosine distance between consecutive sentences using a lightweight embedding
model and only closes a chunk when semantic drift crosses the threshold *or*
the hard token ceiling is reached.  This keeps logically-coherent passages
together even when they span variable token counts.
"""

from __future__ import annotations

import gc
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import numpy as np
from sentence_transformers import SentenceTransformer

from src.config import settings

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Data transfer object
# ─────────────────────────────────────────────────────────────────────────────


@dataclass
class Chunk:
    """Represents one semantically coherent passage extracted from the corpus."""

    chunk_id: int
    text: str
    token_count: int
    source_sentence_range: tuple[int, int] = field(default_factory=lambda: (0, 0))


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────


def _estimate_tokens(text: str) -> int:
    """Lightweight word-count-based token estimator (1 token ≈ 0.75 words)."""
    return max(1, round(len(text.split()) / 0.75))


def _normalise_text(text: str) -> str:
    """Strip leading/trailing whitespace per line and collapse blank lines."""
    lines: List[str] = [ln.strip() for ln in text.splitlines() if ln.strip()]
    return "\n".join(lines)


def _split_sentences(text: str) -> List[str]:
    """
    Regex-based sentence splitter that is stable across NumPy 2.x / spaCy
    absence.  Splits on sentence-ending punctuation followed by whitespace.
    """
    raw_sentences: List[str] = re.split(r"(?<=[.!?])\s+", text)
    return [s.strip() for s in raw_sentences if s.strip()]


def _cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Returns 1 - cosine_similarity for two L2-normalised embedding vectors."""
    a_norm = a / (np.linalg.norm(a) + 1e-10)
    b_norm = b / (np.linalg.norm(b) + 1e-10)
    return float(1.0 - float(np.dot(a_norm, b_norm)))


# ─────────────────────────────────────────────────────────────────────────────
# Ingestion class
# ─────────────────────────────────────────────────────────────────────────────


class WikipediaIngester:
    """
    Loads the Simple English Wikipedia plaintext dump and produces a list of
    semantically coherent :class:`Chunk` objects.

    Parameters
    ----------
    semantic_threshold:
        Cosine distance between consecutive sentence embeddings above which a
        new chunk is started.  Lower values = finer-grained splits.
        Typical range: 0.3 – 0.7.
    chunk_embed_model_name:
        Small SentenceTransformer used *only* for semantic boundary detection.
        Defaults to a lightweight model to keep ingestion fast.
    """

    def __init__(
        self,
        semantic_threshold: float = 0.45,
        chunk_embed_model_name: str = "all-MiniLM-L6-v2",
    ) -> None:
        self.semantic_threshold = semantic_threshold
        self.chunk_embed_model_name = chunk_embed_model_name
        self._chunk_model: Optional[SentenceTransformer] = None

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #

    def load_raw(self, path: Path) -> str:
        """Read plaintext corpus from *path*."""
        logger.info("Loading corpus from %s …", path)
        with open(path, "r", encoding="utf-8") as fh:
            raw = fh.read()
        logger.info("Loaded %.2f MB.", len(raw) / 1e6)
        return raw

    def ingest(self, path: Optional[Path] = None) -> List[Chunk]:
        """
        Full ingestion pipeline: load → normalise → sentence-split →
        semantic chunk.

        Parameters
        ----------
        path:
            Override the corpus path from ``settings.data_path``.

        Returns
        -------
        List[Chunk]
            Ordered list of passage chunks.
        """
        corpus_path = path or settings.data_path
        raw = self.load_raw(corpus_path)
        normalised = _normalise_text(raw)
        sentences = _split_sentences(normalised)
        logger.info("Extracted %d sentences.", len(sentences))
        chunks = self._semantic_chunk(sentences)
        logger.info("Built %d chunks.", len(chunks))
        return chunks

    # ------------------------------------------------------------------ #
    # Core semantic chunker
    # ------------------------------------------------------------------ #

    def _load_chunk_model(self) -> SentenceTransformer:
        if self._chunk_model is None:
            logger.info(
                "Loading boundary detection model: %s", self.chunk_embed_model_name
            )
            self._chunk_model = SentenceTransformer(
                self.chunk_embed_model_name, device="cpu"
            )
        return self._chunk_model

    def _embed_sentences_for_boundary(
        self, sentences: List[str]
    ) -> np.ndarray:
        """Embed all sentences in CPU batches for boundary detection."""
        model = self._load_chunk_model()
        embeddings: np.ndarray = model.encode(
            sentences,
            batch_size=64,
            show_progress_bar=True,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        return embeddings.astype(np.float32)

    def _semantic_chunk(self, sentences: List[str]) -> List[Chunk]:
        """
        Semantic chunker that combines:
          1. Hard token ceiling (``settings.chunk_max_tokens``).
          2. Hard token floor (``settings.chunk_min_tokens``).
          3. Cosine-distance semantic drift threshold.
          4. Overlap carried from the tail of each closed chunk.
        """
        min_tok = settings.chunk_min_tokens
        max_tok = settings.chunk_max_tokens
        overlap_tok = settings.chunk_overlap_tokens

        # ── embed all sentences once ──
        embeddings = self._embed_sentences_for_boundary(sentences)

        chunks: List[Chunk] = []
        current_sents: List[str] = []
        current_tokens: int = 0
        chunk_id: int = 0
        start_idx: int = 0

        def _flush(end_idx: int) -> None:
            nonlocal chunk_id, current_sents, current_tokens, start_idx
            if current_sents:
                text = " ".join(current_sents)
                chunks.append(
                    Chunk(
                        chunk_id=chunk_id,
                        text=text,
                        token_count=_estimate_tokens(text),
                        source_sentence_range=(start_idx, end_idx),
                    )
                )
                chunk_id += 1

                # Build overlap for next chunk
                overlap: List[str] = []
                overlap_count = 0
                for s in reversed(current_sents):
                    st = _estimate_tokens(s)
                    if overlap_count + st > overlap_tok:
                        break
                    overlap.insert(0, s)
                    overlap_count += st

                current_sents = overlap
                current_tokens = overlap_count
                start_idx = end_idx - len(overlap)

        for i, sentence in enumerate(sentences):
            t = _estimate_tokens(sentence)

            # ── semantic boundary check ──
            semantic_break = False
            if current_sents and i > 0:
                dist = _cosine_distance(embeddings[i - 1], embeddings[i])
                semantic_break = dist > self.semantic_threshold

            # ── flush conditions ──
            token_overflow = (current_tokens + t) > max_tok
            enough_content = current_tokens >= min_tok

            if (token_overflow or semantic_break) and enough_content:
                _flush(i)

            current_sents.append(sentence)
            current_tokens += t

        # ── flush tail ──
        if current_tokens >= min_tok:
            _flush(len(sentences))
        elif current_sents and chunks:
            # Merge tiny tail into the last chunk
            tail_text = " ".join(current_sents)
            last = chunks[-1]
            merged_text = last.text + " " + tail_text
            chunks[-1] = Chunk(
                chunk_id=last.chunk_id,
                text=merged_text,
                token_count=_estimate_tokens(merged_text),
                source_sentence_range=(
                    last.source_sentence_range[0],
                    len(sentences),
                ),
            )

        # ── release embedding matrix ──
        del embeddings
        gc.collect()

        return chunks

    def unload_chunk_model(self) -> None:
        """Release the boundary-detection model from memory."""
        if self._chunk_model is not None:
            del self._chunk_model
            self._chunk_model = None
            gc.collect()
            logger.info("Boundary detection model unloaded.")
