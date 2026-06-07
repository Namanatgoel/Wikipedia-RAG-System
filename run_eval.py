"""
run_eval.py
-----------
CLI entry point: load indices → run evaluation set → compute RAGAS metrics →
write JSON report.

Usage::

    python run_eval.py [--samples 20] [--no-ragas]
"""

from __future__ import annotations

import argparse
import logging
import sys

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s – %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("run_eval")


def main(sample_size: int, use_ragas: bool) -> None:
    from src.evaluation import RAGEvaluator
    from src.generation import AnswerGenerator
    from src.retrieval import HybridRetriever
    from src.vector_store import VectorStore

    store = VectorStore()
    store.load()

    retriever = HybridRetriever(store)
    generator = AnswerGenerator()
    generator.load()

    evaluator = RAGEvaluator(retriever, generator)
    report = evaluator.run(sample_size=sample_size, use_ragas=use_ragas)

    print("\n=== Evaluation Summary ===")
    print("Heuristic metrics:")
    for k, v in report["heuristic"].items():
        print(f"  {k}: {v:.4f}")

    if report["ragas"]:
        print("RAGAS metrics:")
        for k, v in report["ragas"].items():
            print(f"  {k}: {v:.4f}")

    from src.config import settings
    print(f"\nFull report → {settings.eval_output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run RAGAS evaluation.")
    parser.add_argument("--samples", type=int, default=None)
    parser.add_argument("--no-ragas", action="store_true", help="Skip RAGAS LLM metrics.")
    args = parser.parse_args()
    main(args.samples or 20, not args.no_ragas)
