"""
run_query.py
------------
CLI entry point: load indices → retrieve → generate → print answer.

Usage::

    python run_query.py "What is gravity?"
"""

from __future__ import annotations

import logging
import sys

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s – %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("run_query")


def main(question: str) -> str:
    from src.generation import AnswerGenerator
    from src.retrieval import HybridRetriever
    from src.vector_store import VectorStore

    store = VectorStore()
    store.load()

    retriever = HybridRetriever(store)
    generator = AnswerGenerator()
    generator.load()

    passages = retriever.retrieve(question)
    answer = generator.generate(question, passages)

    print(f"\nQ: {question}")
    print(f"A: {answer}\n")
    return answer


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python run_query.py \"<question>\"")
        sys.exit(1)
    main(sys.argv[1])
