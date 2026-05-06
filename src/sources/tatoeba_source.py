"""TatoebaSource — yields a Document per UK-EN sentence pair.

Reads the cached TSV produced by `scripts/fetch_tatoeba.py`. Each line is
`uk_sentence\\ten_sentence`. Blank lines and lines without a tab are
skipped silently.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

from llama_index.core.schema import Document


class TatoebaSource:
    """Source: yields a Document per Ukrainian sentence with English gloss."""

    namespace: str = "corpus"

    def __init__(self, tsv_path: Path) -> None:
        self._tsv_path = tsv_path

    def load(self) -> Iterable[Document]:
        with self._tsv_path.open("r", encoding="utf-8") as f:
            for raw in f:
                line = raw.rstrip("\n").rstrip("\r")
                if not line or "\t" not in line:
                    continue
                uk, en = line.split("\t", 1)
                uk = uk.strip()
                en = en.strip()
                if not uk:
                    continue
                yield Document(
                    text=uk,
                    metadata={"translation_en": en, "lang": "uk"},
                )
