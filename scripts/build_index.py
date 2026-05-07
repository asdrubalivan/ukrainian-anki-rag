"""build_index.py — run ingestion pipelines for every source.

Walks every Source registered in the container, runs its namespace's
IngestionPipeline, and prints a token + cost estimate before the actual
embedding round-trip. If the estimate exceeds Config.cost_guard_threshold_usd
the script aborts unless --confirm is passed.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Iterable
from pathlib import Path

# Allow `python scripts/build_index.py` from repo root.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import tiktoken
from llama_index.core.ingestion import IngestionPipeline
from llama_index.core.schema import Document

from src.config import Config
from src.di import build_container
from src.providers.pipeline import CardsPipeline, CorpusPipeline
from src.sources.anki_source import AnkiCollectionSource
from src.sources.tatoeba_source import TatoebaSource


# Per-1M-token pricing (May 2026 standard tier).
PRICING_USD_PER_1M = {
    "text-embedding-3-small": 0.02,
    "text-embedding-3-large": 0.13,
}


def estimate_tokens(documents: Iterable[Document], encoding_name: str = "cl100k_base") -> int:
    enc = tiktoken.get_encoding(encoding_name)
    total = 0
    for doc in documents:
        total += len(enc.encode(doc.text or ""))
    return total


def estimate_cost(total_tokens: int, model: str) -> float:
    rate = PRICING_USD_PER_1M.get(model, 0.02)
    return (total_tokens / 1_000_000) * rate


def run_pipeline(pipeline: IngestionPipeline, documents: list[Document], *, label: str) -> int:
    if not documents:
        print(f"[{label}] no documents to ingest, skipping")
        return 0
    nodes = pipeline.run(documents=documents, show_progress=True)
    print(f"[{label}] ingested {len(nodes)} nodes from {len(documents)} documents")
    return len(nodes)


def main() -> int:
    parser = argparse.ArgumentParser(description="Build Anki + corpus indices")
    parser.add_argument(
        "--confirm",
        action="store_true",
        help="Acknowledge the cost estimate and proceed with embedding.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Estimate tokens/cost only; do not embed.",
    )
    parser.add_argument(
        "--namespace",
        choices=["cards", "corpus", "all"],
        default="all",
    )
    args = parser.parse_args()

    container = build_container()
    cfg = container.get(Config)

    cards_docs: list[Document] = []
    corpus_docs: list[Document] = []
    if args.namespace in ("cards", "all"):
        cards_src = container.get(AnkiCollectionSource)
        cards_docs = list(cards_src.load())
    if args.namespace in ("corpus", "all"):
        if cfg.tatoeba_tsv_path.exists():
            corpus_src = container.get(TatoebaSource)
            corpus_docs = list(corpus_src.load())
        else:
            print(f"[corpus] {cfg.tatoeba_tsv_path} missing — run scripts/fetch_tatoeba.py first")

    cards_tokens = estimate_tokens(cards_docs)
    corpus_tokens = estimate_tokens(corpus_docs)
    total_tokens = cards_tokens + corpus_tokens
    estimated_cost = estimate_cost(total_tokens, cfg.embedding_model)

    print(f"\nEmbedding model: {cfg.embedding_model}")
    print(f"Cards documents : {len(cards_docs):>6}  ({cards_tokens:>10,} tokens)")
    print(f"Corpus documents: {len(corpus_docs):>6}  ({corpus_tokens:>10,} tokens)")
    print(f"Total tokens    : {total_tokens:>10,}")
    print(f"Estimated cost  : ${estimated_cost:.4f}")
    print(f"Cost guard      : ${cfg.cost_guard_threshold_usd:.4f}")

    if args.dry_run:
        return 0

    if estimated_cost > cfg.cost_guard_threshold_usd and not args.confirm:
        print(
            "\nEstimated cost exceeds cost_guard_threshold_usd. "
            "Re-run with --confirm to proceed.",
            file=sys.stderr,
        )
        return 2

    if cards_docs:
        cards_pipe = container.get(CardsPipeline)
        run_pipeline(cards_pipe, cards_docs, label="cards")
    if corpus_docs:
        corpus_pipe = container.get(CorpusPipeline)
        run_pipeline(corpus_pipe, corpus_docs, label="corpus")

    print("\nDone.")
    container.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
