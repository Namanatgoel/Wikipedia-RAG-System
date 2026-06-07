"""
evaluation.py
-------------
Automated evaluation pipeline using the RAGAS framework.

Metrics computed
~~~~~~~~~~~~~~~~
* **Context Precision** – Are the retrieved passages relevant to the question?
  (Measures retrieval precision.)
* **Context Recall** – Do the retrieved passages contain all the information
  needed to answer the question?
* **Answer Relevance** – Is the generated answer relevant to the question?
* **Faithfulness** – Is the generated answer grounded in the retrieved context?
  (Hallucination inverse metric.)

RAGAS metric formulae
~~~~~~~~~~~~~~~~~~~~~
Context Precision@K:
    CP@K = (Σ_{k=1}^{K}  precision@k · rel_k) / |{relevant docs}|

where ``precision@k`` is precision of the top-k list and ``rel_k ∈ {0,1}``.

Faithfulness:
    F = |{claims in answer supported by context}| / |{all claims in answer}|

Answer Relevance:
    AR = mean cosine_similarity(question, generated_questions_from_answer)

Dataset format expected by RAGAS::

    {
        "question": str,
        "answer": str,
        "contexts": List[str],
        "ground_truth": str        # required for Context Recall
    }

This module constructs that dataset from a provided eval question-answer set
and the live RAG pipeline, then writes results to ``settings.eval_output_path``.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.config import settings
from src.generation import AnswerGenerator
from src.ingestion import Chunk
from src.retrieval import HybridRetriever, RetrievedPassage

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Evaluation question schema
# ─────────────────────────────────────────────────────────────────────────────


@dataclass
class EvalQuestion:
    """A single evaluation sample with question and expected reference answer."""

    question: str
    ground_truth: str


@dataclass
class EvalResult:
    """Stores the pipeline output for one evaluation sample."""

    question: str
    ground_truth: str
    generated_answer: str
    retrieved_contexts: List[str] = field(default_factory=list)


# ─────────────────────────────────────────────────────────────────────────────
# Built-in evaluation set (Simple English Wikipedia domain)
# ─────────────────────────────────────────────────────────────────────────────

DEFAULT_EVAL_QUESTIONS: List[EvalQuestion] = [
    EvalQuestion("What is gravity?", "Gravity is a force that pulls objects toward each other. On Earth, it keeps us on the ground."),
    EvalQuestion("What is photosynthesis?", "Photosynthesis is the process plants use to turn sunlight and carbon dioxide into food and oxygen."),
    EvalQuestion("Who was Albert Einstein?", "Albert Einstein was a physicist who developed the theory of relativity and won the Nobel Prize in Physics."),
    EvalQuestion("What is the Moon?", "The Moon is Earth's only natural satellite that orbits our planet and affects ocean tides."),
    EvalQuestion("What is DNA?", "DNA is a molecule that carries genetic information and determines the traits of living organisms."),
    EvalQuestion("What is a mammal?", "A mammal is a warm-blooded animal that has hair or fur and feeds its young with milk."),
    EvalQuestion("What is the Sun?", "The Sun is the star at the center of our solar system that provides light and heat to Earth."),
    EvalQuestion("What is democracy?", "Democracy is a system of government where citizens vote to choose their leaders and make decisions."),
    EvalQuestion("What is electricity?", "Electricity is the flow of electrons through a conductor that powers devices and machines."),
    EvalQuestion("Who was Isaac Newton?", "Isaac Newton was a scientist who discovered the laws of motion and gravity."),
    EvalQuestion("What is evolution?", "Evolution is the process by which living things change over many generations through natural selection."),
    EvalQuestion("What is a computer?", "A computer is an electronic machine that processes data and performs calculations following programmed instructions."),
    EvalQuestion("What is climate change?", "Climate change refers to long-term shifts in global temperatures and weather patterns, often caused by human activities."),
    EvalQuestion("What is a black hole?", "A black hole is a region in space where gravity is so strong that nothing, not even light, can escape from it."),
    EvalQuestion("Who was Marie Curie?", "Marie Curie was a scientist who discovered radioactivity and won two Nobel Prizes in physics and chemistry."),
    EvalQuestion("What is the capital of Mars?", settings.refusal_message),
    EvalQuestion("Who is the president of Jupiter?", settings.refusal_message),
    EvalQuestion("What is the GDP of Atlantis?", settings.refusal_message),
    EvalQuestion("Who won the 2050 World Cup?", settings.refusal_message),
    EvalQuestion("What is the phone number of the Moon?", settings.refusal_message),
]


# ─────────────────────────────────────────────────────────────────────────────
# Evaluator
# ─────────────────────────────────────────────────────────────────────────────


class RAGEvaluator:
    """
    Runs the full RAG pipeline over an evaluation set and computes RAGAS
    metrics (Context Precision, Context Recall, Answer Relevance, Faithfulness).

    Parameters
    ----------
    retriever:
        A loaded :class:`~src.retrieval.HybridRetriever`.
    generator:
        A loaded :class:`~src.generation.AnswerGenerator`.
    eval_questions:
        Evaluation samples.  Defaults to :data:`DEFAULT_EVAL_QUESTIONS`.
    """

    def __init__(
        self,
        retriever: HybridRetriever,
        generator: AnswerGenerator,
        eval_questions: Optional[List[EvalQuestion]] = None,
    ) -> None:
        self._retriever = retriever
        self._generator = generator
        self._eval_questions = eval_questions or DEFAULT_EVAL_QUESTIONS

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #

    def run(
        self,
        sample_size: Optional[int] = None,
        output_path: Optional[Path] = None,
        use_ragas: bool = True,
    ) -> Dict[str, Any]:
        """
        Execute the evaluation pipeline.

        Parameters
        ----------
        sample_size:
            Number of questions to evaluate (defaults to ``settings.eval_sample_size``).
        output_path:
            Where to write JSON results (defaults to ``settings.eval_output_path``).
        use_ragas:
            If True and ``ragas`` is installed, compute LLM-based RAGAS metrics.
            If False, returns heuristic metrics only (faster, no OpenAI key needed).

        Returns
        -------
        Dict[str, Any]
            Dictionary of metric names to float scores plus per-sample results.
        """
        n = sample_size or settings.eval_sample_size
        questions = self._eval_questions[:n]

        logger.info("Running evaluation on %d samples …", len(questions))
        eval_results: List[EvalResult] = self._run_pipeline(questions)

        heuristic_metrics = self._compute_heuristic_metrics(eval_results)
        logger.info("Heuristic metrics: %s", heuristic_metrics)

        ragas_metrics: Dict[str, float] = {}
        if use_ragas:
            ragas_metrics = self._compute_ragas_metrics(eval_results)
            logger.info("RAGAS metrics: %s", ragas_metrics)

        report: Dict[str, Any] = {
            "n_samples": len(questions),
            "heuristic": heuristic_metrics,
            "ragas": ragas_metrics,
            "per_sample": [
                {
                    "question": r.question,
                    "ground_truth": r.ground_truth,
                    "generated_answer": r.generated_answer,
                    "retrieved_contexts": r.retrieved_contexts,
                }
                for r in eval_results
            ],
        }

        out = output_path or settings.eval_output_path
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2, ensure_ascii=False)
        logger.info("Evaluation report written → %s", out)

        return report

    # ------------------------------------------------------------------ #
    # Pipeline execution
    # ------------------------------------------------------------------ #

    def _run_pipeline(self, questions: List[EvalQuestion]) -> List[EvalResult]:
        results: List[EvalResult] = []
        for i, eq in enumerate(questions):
            logger.info("[%d/%d] %s", i + 1, len(questions), eq.question)
            passages: List[RetrievedPassage] = self._retriever.retrieve(eq.question)
            contexts: List[str] = [p.chunk.text for p in passages]
            answer: str = self._generator.generate(eq.question, passages)
            results.append(
                EvalResult(
                    question=eq.question,
                    ground_truth=eq.ground_truth,
                    generated_answer=answer,
                    retrieved_contexts=contexts,
                )
            )
        return results

    # ------------------------------------------------------------------ #
    # Heuristic metrics (no external API required)
    # ------------------------------------------------------------------ #

    @staticmethod
    def _compute_heuristic_metrics(
        results: List[EvalResult],
    ) -> Dict[str, float]:
        """
        Fast, reference-free heuristic metrics computed locally.

        * ``hallucination_rate`` – fraction of samples where the answer
          contains >20 % words unseen in context (proxy for faithfulness).
        * ``refusal_accuracy`` – for samples whose ground truth IS the refusal
          message, fraction where the system also refused.
        * ``answer_non_empty_rate`` – fraction of non-refusal answers that
          are non-empty (basic completeness check).
        """
        refusal_msg = settings.refusal_message.lower()
        hallucinated = 0
        correct_refusals = 0
        refusal_samples = 0
        non_empty = 0
        non_refusal_samples = 0

        for r in results:
            answer_words = set(r.generated_answer.lower().split())
            context_words = set(" ".join(r.retrieved_contexts).lower().split())
            _STOP = {"the", "a", "an", "is", "are", "was", "were", "of", "in", "to",
                     "and", "or", "it", "this", "that", "with", "for", "be", "not"}
            content = [w for w in answer_words if w not in _STOP]
            if content:
                unseen = [w for w in content if w not in context_words]
                if len(unseen) / len(content) > settings.hallucination_threshold:
                    hallucinated += 1

            if r.ground_truth.lower() == refusal_msg:
                refusal_samples += 1
                if r.generated_answer.lower() == refusal_msg:
                    correct_refusals += 1
            else:
                non_refusal_samples += 1
                if r.generated_answer.strip() and r.generated_answer.lower() != refusal_msg:
                    non_empty += 1

        total = len(results)
        return {
            "hallucination_rate": hallucinated / total if total else 0.0,
            "refusal_accuracy": correct_refusals / refusal_samples if refusal_samples else 0.0,
            "answer_coverage_rate": non_empty / non_refusal_samples if non_refusal_samples else 0.0,
        }

    # ------------------------------------------------------------------ #
    # RAGAS metrics
    # ------------------------------------------------------------------ #

    @staticmethod
    def _compute_ragas_metrics(
        results: List[EvalResult],
    ) -> Dict[str, float]:
        """
        Compute RAGAS metrics using the ``ragas`` library.

        Requires an OpenAI-compatible API key in the environment
        (``OPENAI_API_KEY``).  Returns an empty dict with a warning if the
        library or key is unavailable.
        """
        try:
            from datasets import Dataset
            from ragas import evaluate
            from ragas.metrics import (
                answer_relevancy,
                context_precision,
                context_recall,
                faithfulness,
            )
        except ImportError:
            logger.warning(
                "ragas or datasets not installed – skipping RAGAS metrics. "
                "Install with: pip install ragas datasets"
            )
            return {}

        # Build HuggingFace Dataset expected by RAGAS
        data = {
            "question": [r.question for r in results],
            "answer": [r.generated_answer for r in results],
            "contexts": [r.retrieved_contexts for r in results],
            "ground_truth": [r.ground_truth for r in results],
        }
        dataset = Dataset.from_dict(data)

        try:
            ragas_result = evaluate(
                dataset,
                metrics=[
                    context_precision,
                    context_recall,
                    answer_relevancy,
                    faithfulness,
                ],
            )
        except Exception as exc:
            logger.error("RAGAS evaluation failed: %s", exc)
            return {}

        return {
            "context_precision": float(ragas_result["context_precision"]),
            "context_recall": float(ragas_result["context_recall"]),
            "answer_relevancy": float(ragas_result["answer_relevancy"]),
            "faithfulness": float(ragas_result["faithfulness"]),
        }
