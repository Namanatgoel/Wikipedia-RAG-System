"""
run_ingest.py
-------------
CLI entry point: load corpus → chunk → embed → build indices → save.

Usage::

    python run_ingest.py [--data path/to/AllCombined.txt]
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s – %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("run_ingest")


def main(data_path: Path) -> None:
    from src.ingestion import WikipediaIngester
    from src.vector_store import VectorStore

    logger.info("=== Ingestion pipeline start ===")

    ingester = WikipediaIngester()
    chunks = ingester.ingest(data_path)
    ingester.unload_chunk_model()

    store = VectorStore()
    store.build(chunks)
    store.save()
    store.unload_embed_model()

    logger.info("=== Ingestion pipeline complete ===")
    logger.info("Chunks: %d | Index dir: %s", len(chunks), "artifacts/index")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the RAG ingestion pipeline.")
    parser.add_argument(
        "--data",
        type=Path,
        default=None,
        help="Path to AllCombined.txt (defaults to settings.data_path)",
    )
    args = parser.parse_args()

    from src.config import settings
    path = args.data or settings.data_path
    main(path)
