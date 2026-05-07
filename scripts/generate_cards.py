"""generate_cards.py — end-to-end card generation.

Builds a CardNeed, runs the orchestrator, writes a TSV under output/, and
(optionally) writes back tags onto the source Anki collection.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import get_args

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from anki.collection import Collection

from src.anki.access import add_tags_to_notes
from src.config import Config
from src.di import build_container
from src.needs import CardNeed, NeedKind
from src.orchestrator import fulfill_in_container
from src.output import write_drafts_csv

KINDS: tuple[str, ...] = get_args(NeedKind)


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate Anki cards from a CardNeed")
    parser.add_argument(
        "--need",
        choices=KINDS,
        required=True,
        help="Strategy/generator dispatch key.",
    )
    parser.add_argument("--query", required=True, help="Topic, lemma, or grammar target.")
    parser.add_argument("--count", type=int, default=5, help="Target number of cards.")
    parser.add_argument(
        "--write-tag",
        type=str,
        default=None,
        help="If set, add this tag to the SOURCE struggling notes returned by retrieval.",
    )
    args = parser.parse_args()

    container = build_container()
    cfg = container.get(Config)

    need = CardNeed(kind=args.need, query=args.query, target_count=args.count)
    drafts = fulfill_in_container(container, need)

    if not drafts:
        print(
            "No drafts produced. Check ANTHROPIC_API_KEY is set and the "
            "indices have been built (scripts/build_index.py).",
            file=sys.stderr,
        )
        container.close()
        return 1

    out_path = write_drafts_csv(drafts, cfg.output_dir, prefix=args.need)
    print(f"Wrote {len(drafts)} drafts to {out_path}")

    if args.write_tag:
        col = container.get(Collection)
        # Tag the user's existing struggling notes that would benefit from these cards.
        # We re-use the prereq retrieval shape: pull nodes via the strategy and
        # tag the underlying notes.
        from src.strategies.base import RetrievalStrategy

        with container() as ctx:
            strategies = ctx.get(dict[str, RetrievalStrategy])
            retriever = strategies[args.need].build_retriever()
            nodes = retriever.retrieve(args.query)
        nids = []
        for n in nodes:
            nid = n.node.metadata.get("nid")
            if isinstance(nid, int):
                nids.append(nid)
        if nids:
            add_tags_to_notes(col, nids, [args.write_tag])
            print(f"Tagged {len(nids)} notes with '{args.write_tag}'.")

    container.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
