"""
config.py
---------
Centralised configuration management for the Wikipedia RAG system.
All hyper-parameters, model identifiers, and path declarations live here.
Consumed by every other module via `from src.config import settings`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """
    Immutable, environment-overridable configuration block.

    Environment variables (prefixed with RAG_) override defaults, e.g.::

        RAG_BATCH_SIZE=32 python -m src.generation
    """

    model_config = SettingsConfigDict(
        env_prefix="RAG_",
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
    )

    # ------------------------------------------------------------------ #
    # Paths
    # ------------------------------------------------------------------ #
    data_path: Path = Field(
        default=Path("data/AllCombined.txt"),
        description="Path to the raw Simple English Wikipedia plaintext dump.",
    )
    index_dir: Path = Field(
        default=Path("artifacts/index"),
        description="Directory for persisted FAISS index and BM25 corpus.",
    )
    artifacts_dir: Path = Field(
        default=Path("artifacts"),
        description="Root artefact directory (models, indices, logs).",
    )
    eval_output_path: Path = Field(
        default=Path("artifacts/eval_results.json"),
        description="Where RAGAS evaluation results are written.",
    )

    # ------------------------------------------------------------------ #
    # Chunking
    # ------------------------------------------------------------------ #
    chunk_min_tokens: int = Field(default=300, ge=50, le=1000)
    chunk_max_tokens: int = Field(default=600, ge=100, le=2000)
    chunk_overlap_tokens: int = Field(default=100, ge=0, le=500)

    # ------------------------------------------------------------------ #
    # Embedding model
    # ------------------------------------------------------------------ #
    embedding_model_name: str = Field(
        default="intfloat/e5-large",
        description="SentenceTransformer model for dense retrieval.",
    )
    embedding_batch_size: int = Field(
        default=16,
        ge=1,
        le=512,
        description="Batch size for embedding inference. Tune per GPU VRAM.",
    )
    embedding_prefix_passage: str = Field(default="passage: ")
    embedding_prefix_query: str = Field(default="query: ")

    # ------------------------------------------------------------------ #
    # Retrieval
    # ------------------------------------------------------------------ #
    retrieval_top_k_dense: int = Field(
        default=20,
        ge=1,
        description="Number of candidates fetched from FAISS before RRF.",
    )
    retrieval_top_k_sparse: int = Field(
        default=20,
        ge=1,
        description="Number of candidates fetched from BM25 before RRF.",
    )
    retrieval_top_k_rerank: int = Field(
        default=3,
        ge=1,
        description="Final top-K after Cross-Encoder re-ranking.",
    )
    rrf_k_constant: int = Field(
        default=60,
        ge=1,
        description="RRF smoothing constant (standard value: 60).",
    )

    # ------------------------------------------------------------------ #
    # Re-ranking
    # ------------------------------------------------------------------ #
    reranker_model_name: str = Field(
        default="cross-encoder/ms-marco-MiniLM-L-6-v2",
        description="Cross-Encoder model for passage re-ranking.",
    )
    reranker_batch_size: int = Field(default=32, ge=1)

    # ------------------------------------------------------------------ #
    # Generation
    # ------------------------------------------------------------------ #
    generator_model_name: str = Field(
        default="google/flan-t5-base",
        description="Seq2Seq LM for answer generation (≤250M params).",
    )
    generator_max_input_tokens: int = Field(default=1024, ge=128)
    generator_max_new_tokens: int = Field(default=80, ge=8)
    generator_do_sample: bool = Field(
        default=False, description="Deterministic generation: always False."
    )
    post_process_max_sentences: int = Field(default=3, ge=1)
    hallucination_threshold: float = Field(
        default=0.2,
        ge=0.0,
        le=1.0,
        description="Max fraction of unseen words before refusal.",
    )
    refusal_message: str = Field(
        default="Not enough information in the Simple Wikipedia dataset."
    )

    # ------------------------------------------------------------------ #
    # Hardware
    # ------------------------------------------------------------------ #
    device: Literal["auto", "cuda", "cpu"] = Field(
        default="auto",
        description="Compute device. 'auto' selects CUDA if available.",
    )
    use_fp16: bool = Field(
        default=True,
        description="Store FAISS vectors in float16 to reduce VRAM footprint.",
    )

    # ------------------------------------------------------------------ #
    # Evaluation (RAGAS)
    # ------------------------------------------------------------------ #
    eval_sample_size: int = Field(
        default=20,
        ge=1,
        description="Number of Q-A pairs sampled for RAGAS evaluation.",
    )

    # ------------------------------------------------------------------ #
    # Validators
    # ------------------------------------------------------------------ #
    @field_validator("chunk_max_tokens")
    @classmethod
    def max_must_exceed_min(cls, v: int, info: object) -> int:  # type: ignore[override]
        data = getattr(info, "data", {})
        min_val = data.get("chunk_min_tokens", 300)
        if v <= min_val:
            raise ValueError(
                f"chunk_max_tokens ({v}) must be greater than "
                f"chunk_min_tokens ({min_val})."
            )
        return v

    @field_validator("chunk_overlap_tokens")
    @classmethod
    def overlap_must_be_less_than_min(cls, v: int, info: object) -> int:  # type: ignore[override]
        data = getattr(info, "data", {})
        min_val = data.get("chunk_min_tokens", 300)
        if v >= min_val:
            raise ValueError(
                f"chunk_overlap_tokens ({v}) must be less than "
                f"chunk_min_tokens ({min_val})."
            )
        return v


# Module-level singleton consumed by all other modules.
settings = Settings()
