"""CSV writer for Anki import.

Anki's CSV import expects: front;back;tags (separator configurable in
the import dialog). We use tab-separated output to avoid escaping issues
with semicolons or commas inside Ukrainian text. Tags are space-separated.
"""

from __future__ import annotations

import csv
from datetime import datetime
from pathlib import Path

from src.needs import CardDraft


def write_drafts_csv(drafts: list[CardDraft], output_dir: Path, *, prefix: str = "") -> Path:
    """Write a TSV under output_dir/<prefix>_<timestamp>.tsv. Returns the path."""
    output_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    name = f"{prefix}_{ts}.tsv" if prefix else f"{ts}.tsv"
    path = output_dir / name
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, delimiter="\t", quoting=csv.QUOTE_MINIMAL)
        writer.writerow(["front", "back", "tags"])
        for d in drafts:
            writer.writerow([d.front, d.back, " ".join(d.tags)])
    return path
