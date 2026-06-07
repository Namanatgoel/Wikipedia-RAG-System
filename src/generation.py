"""
generation.py
-------------
Deterministic answer generation pipeline.

Stages
~~~~~~
1. **Context assembly** – Concatenate re-ranked passages in order.
2. **Prompt engineering** – Strict, grounded prompt that prohibits
   hallucination and enforces the Simple-English brevity constraint.
3. **LLM inference** – Flan-T5 Seq2Seq with ``do_sample=False`` (greedy
   decoding) for full determinism.
4. **Post-processing** – Remove parenthetical clutter, enforce 3-sentence
   cap, merge fragments, and apply the word-overlap hallucination guard.
"""

from __future__ import annotations

import gc
import logging
import re
from typing import List, Optional

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, PreTrainedTokenizerBase

from src.config import settings
from src.retrieval import RetrievedPassage

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# Prompt template
# ─────────────────────────────────────────────────────────────────────────────

_PROMPT_TEMPLATE = """\
Answer the question using ONLY the provided context.
Do NOT add information not in the context.
If the answer is not present, output exactly:
"{refusal}"
Write in simple English. Maximum 3 short sentences. No bullet points.

Question: {question}

Context:
{context}

Answer:"""


# ─────────────────────────────────────────────────────────────────────────────
# Generator
# ─────────────────────────────────────────────────────────────────────────────


class AnswerGenerator:
    """
    Encapsulates loading, prompt construction, greedy decoding, and
    post-processing for one Seq2Seq language model.

    Parameters
    ----------
    model_name:
        HuggingFace model identifier.  Defaults to ``settings.generator_model_name``.
    """

    def __init__(self, model_name: Optional[str] = None) -> None:
        self._model_name: str = model_name or settings.generator_model_name
        self._device: str = self._resolve_device()
        self._tokenizer: Optional[PreTrainedTokenizerBase] = None
        self._model: Optional[AutoModelForSeq2SeqLM] = None

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #

    def load(self) -> None:
        """Load tokenizer and model weights onto the configured device."""
        logger.info("Loading generator: %s on %s …", self._model_name, self._device)
        self._tokenizer = AutoTokenizer.from_pretrained(self._model_name)
        self._model = AutoModelForSeq2SeqLM.from_pretrained(self._model_name)
        self._model.to(self._device)  # type: ignore[union-attr]
        self._model.eval()  # type: ignore[union-attr]
        logger.info("Generator loaded.")

    def generate(
        self,
        question: str,
        passages: List[RetrievedPassage],
    ) -> str:
        """
        Full generation pipeline: context assembly → prompt → decode →
        post-process.

        Parameters
        ----------
        question:
            The user's natural-language question.
        passages:
            Ordered list of :class:`~src.retrieval.RetrievedPassage` objects
            from the retrieval stage.

        Returns
        -------
        str
            Final, post-processed answer string.
        """
        self._ensure_loaded()
        context = self._assemble_context(passages)
        prompt = self._build_prompt(question, context)
        raw_answer = self._decode(prompt)
        final_answer = self._post_process(raw_answer, context)
        return final_answer

    def unload(self) -> None:
        """Release model and tokenizer from device memory."""
        if self._model is not None:
            del self._model
            self._model = None
        if self._tokenizer is not None:
            del self._tokenizer
            self._tokenizer = None
        gc.collect()
        logger.info("Generator unloaded.")

    # ------------------------------------------------------------------ #
    # Context assembly
    # ------------------------------------------------------------------ #

    @staticmethod
    def _assemble_context(passages: List[RetrievedPassage]) -> str:
        """Concatenate passage texts separated by a blank line."""
        return "\n\n".join(p.chunk.text for p in passages)

    # ------------------------------------------------------------------ #
    # Prompt construction
    # ------------------------------------------------------------------ #

    @staticmethod
    def _build_prompt(question: str, context: str) -> str:
        return _PROMPT_TEMPLATE.format(
            refusal=settings.refusal_message,
            question=question,
            context=context,
        )

    # ------------------------------------------------------------------ #
    # LLM decoding (deterministic)
    # ------------------------------------------------------------------ #

    def _decode(self, prompt: str) -> str:
        """Greedy decode with no sampling – fully deterministic."""
        inputs = self._tokenizer(  # type: ignore[misc]
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=settings.generator_max_input_tokens,
        ).to(self._device)

        with torch.no_grad():
            output_ids = self._model.generate(  # type: ignore[union-attr]
                **inputs,
                max_new_tokens=settings.generator_max_new_tokens,
                do_sample=False,  # greedy
                num_beams=1,
                early_stopping=True,
            )

        decoded: str = self._tokenizer.decode(  # type: ignore[misc]
            output_ids[0], skip_special_tokens=True
        )
        return decoded.strip()

    # ------------------------------------------------------------------ #
    # Post-processing
    # ------------------------------------------------------------------ #

    def _post_process(self, raw_answer: str, context: str) -> str:
        """
        Rule-based post-processor applied after LLM decoding.

        Steps
        ~~~~~
        1. Remove parenthetical clutter ``(…)``.
        2. Split into sentences; enforce 3-sentence maximum.
        3. Merge very short sentences (< 5 words) into the preceding one.
        4. Apply word-overlap hallucination guard.
        5. Enforce the refusal message if the output is empty or hallucinated.
        """
        # 1. Strip parentheses
        cleaned = re.sub(r"\([^)]*\)", "", raw_answer)
        # 2. Sentence-split and cap
        sentences = re.split(r"(?<=[.!?])\s+", cleaned)
        sentences = [s.strip() for s in sentences if s.strip()]
        sentences = sentences[: settings.post_process_max_sentences]

        # 3. Merge very short sentences
        merged: List[str] = []
        for s in sentences:
            if merged and len(s.split()) < 5:
                merged[-1] = merged[-1].rstrip(".!?") + "; " + s
            else:
                merged.append(s)

        final = " ".join(merged).strip()

        if not final:
            return settings.refusal_message

        # 4. Hallucination guard: fraction of answer words not in context
        context_words = set(context.lower().split())
        answer_words = final.lower().split()
        # Ignore common stop-words to avoid false positives
        _STOP = {
            "the", "a", "an", "is", "are", "was", "were", "be", "been",
            "being", "have", "has", "had", "do", "does", "did", "will",
            "would", "could", "should", "may", "might", "shall", "can",
            "of", "in", "on", "at", "to", "for", "with", "by", "from",
            "and", "or", "but", "not", "it", "its", "this", "that",
        }
        content_words = [w for w in answer_words if w not in _STOP]
        if content_words:
            unseen = [w for w in content_words if w not in context_words]
            hallucination_ratio = len(unseen) / len(content_words)
            if hallucination_ratio > settings.hallucination_threshold:
                logger.debug(
                    "Hallucination ratio %.2f > threshold %.2f – refusing.",
                    hallucination_ratio,
                    settings.hallucination_threshold,
                )
                return settings.refusal_message

        return final

    # ------------------------------------------------------------------ #
    # Private helpers
    # ------------------------------------------------------------------ #

    @staticmethod
    def _resolve_device() -> str:
        if settings.device == "auto":
            return "cuda" if torch.cuda.is_available() else "cpu"
        return settings.device

    def _ensure_loaded(self) -> None:
        if self._model is None or self._tokenizer is None:
            self.load()
