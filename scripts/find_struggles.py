"""find_struggles.py — list Anki cards the user is currently struggling with.

Heuristic (see src/anki/access.py): cards with `lapses >= --min-lapses` OR
`0 < ease <= --max-ease`. Output is JSON (one record per card) so it can
be piped into other tools (e.g. xargs into generate_cards.py).
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from anki.collection import Collection

from src.anki.access import find_struggling
from src.di import build_container


def main() -> int:
    parser = argparse.ArgumentParser(description="List struggling Anki cards")
    parser.add_argument("--min-lapses", type=int, default=3)
    parser.add_argument("--max-ease", type=int, default=2000)
    parser.add_argument("--deck", type=str, default=None)
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument(
        "--format",
        choices=["json", "table"],
        default="json",
    )
    args = parser.parse_args()

    container = build_container()
    col = container.get(Collection)

    cards = find_struggling(
        col,
        min_lapses=args.min_lapses,
        max_ease=args.max_ease,
        deck=args.deck,
    )
    cards = cards[: args.limit]

    if args.format == "json":
        json.dump([asdict(c) for c in cards], sys.stdout, ensure_ascii=False, indent=2)
        sys.stdout.write("\n")
    else:
        print(f"{'nid':>12} {'lapses':>6} {'ease':>5} front")
        for c in cards:
            front = c.front.replace("\n", " ")[:60]
            print(f"{c.note_id:>12} {c.lapses:>6} {c.ease:>5} {front}")

    container.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
