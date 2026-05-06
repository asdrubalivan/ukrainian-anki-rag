"""Fetch Ukrainian-English sentence pairs from Tatoeba and cache as TSV.

Pipeline:

1. Download `ukr_sentences.tsv.bz2` (Ukrainian sentence id, lang, text).
2. Download `eng_sentences.tsv.bz2` (English sentence id, lang, text).
3. Download `ukr-eng_links.tsv.bz2` (ukr_id <-> eng_id translation links).
4. Join in memory, write `data/tatoeba_uk_en.tsv` with rows
   `uk_sentence\\ten_sentence` (one pair per line; if a Ukrainian sentence
   has multiple English translations, each is emitted on its own line).

The Tatoeba per-language exports are far smaller than the global
`sentences.csv` (~2 MB Ukrainian, ~25 MB English compressed), so this
runs in well under a minute on a normal connection. The result is
gitignored — re-run with --force to refresh.
"""

from __future__ import annotations

import argparse
import bz2
import sys
import urllib.request
from pathlib import Path

# URL roots verified live (2026-05) at:
#   https://downloads.tatoeba.org/exports/per_language/{ukr,eng}/
TATOEBA_BASE = "https://downloads.tatoeba.org/exports/per_language"
URL_UKR_SENTENCES = f"{TATOEBA_BASE}/ukr/ukr_sentences.tsv.bz2"
URL_ENG_SENTENCES = f"{TATOEBA_BASE}/eng/eng_sentences.tsv.bz2"
URL_UKR_ENG_LINKS = f"{TATOEBA_BASE}/ukr/ukr-eng_links.tsv.bz2"

DEFAULT_OUTPUT = Path("data/tatoeba_uk_en.tsv")


def _download(url: str, dest: Path) -> None:
    """Stream a URL to a local file."""
    print(f"  downloading {url}", flush=True)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url) as resp, dest.open("wb") as out:
        # Chunked write so we don't load 25 MB into memory all at once.
        while True:
            chunk = resp.read(64 * 1024)
            if not chunk:
                break
            out.write(chunk)


def _read_sentences_bz2(path: Path) -> dict[int, str]:
    """Parse a Tatoeba sentence TSV (id, lang, text) into {id: text}."""
    out: dict[int, str] = {}
    with bz2.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            try:
                sid = int(parts[0])
            except ValueError:
                continue
            text = parts[2].strip()
            if not text:
                continue
            out[sid] = text
    return out


def _read_links_bz2(path: Path) -> list[tuple[int, int]]:
    """Parse the link TSV (ukr_id, eng_id) into a list of int pairs."""
    pairs: list[tuple[int, int]] = []
    with bz2.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 2:
                continue
            try:
                pairs.append((int(parts[0]), int(parts[1])))
            except ValueError:
                continue
    return pairs


def fetch(output: Path, *, force: bool, cache_dir: Path) -> int:
    """Download + join Tatoeba data; return number of pair lines written."""
    if output.exists() and not force:
        print(f"{output} already exists; use --force to refresh.")
        with output.open("r", encoding="utf-8") as f:
            return sum(1 for _ in f)

    cache_dir.mkdir(parents=True, exist_ok=True)
    ukr_bz2 = cache_dir / "ukr_sentences.tsv.bz2"
    eng_bz2 = cache_dir / "eng_sentences.tsv.bz2"
    links_bz2 = cache_dir / "ukr-eng_links.tsv.bz2"

    print("Step 1/4: download")
    if force or not ukr_bz2.exists():
        _download(URL_UKR_SENTENCES, ukr_bz2)
    if force or not eng_bz2.exists():
        _download(URL_ENG_SENTENCES, eng_bz2)
    if force or not links_bz2.exists():
        _download(URL_UKR_ENG_LINKS, links_bz2)

    print("Step 2/4: parse Ukrainian sentences")
    ukr = _read_sentences_bz2(ukr_bz2)
    print(f"  {len(ukr):,} Ukrainian sentences")

    print("Step 3/4: parse English sentences")
    eng = _read_sentences_bz2(eng_bz2)
    print(f"  {len(eng):,} English sentences")

    print("Step 4/4: join via links and write TSV")
    links = _read_links_bz2(links_bz2)
    print(f"  {len(links):,} ukr<->eng links")

    output.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with output.open("w", encoding="utf-8") as out:
        for ukr_id, eng_id in links:
            uk_text = ukr.get(ukr_id)
            en_text = eng.get(eng_id)
            if not uk_text or not en_text:
                continue
            # Tatoeba sentences should not contain tabs/newlines, but be safe.
            uk_text = uk_text.replace("\t", " ").replace("\n", " ")
            en_text = en_text.replace("\t", " ").replace("\n", " ")
            out.write(f"{uk_text}\t{en_text}\n")
            written += 1

    print(f"Wrote {written:,} UK-EN pairs to {output}")
    return written


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Download + cache Ukrainian-English sentence pairs from Tatoeba.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"Destination TSV (default: {DEFAULT_OUTPUT}).",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path("data/.tatoeba_cache"),
        help="Where to store the downloaded .bz2 files (default: data/.tatoeba_cache).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download and re-build even if outputs exist.",
    )
    args = parser.parse_args(argv)

    fetch(args.output, force=args.force, cache_dir=args.cache_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
