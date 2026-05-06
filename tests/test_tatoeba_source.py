"""Tests for TatoebaSource."""

from __future__ import annotations

from pathlib import Path

from src.sources.tatoeba_source import TatoebaSource


def _write_tsv(path: Path, lines: list[str]) -> None:
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_namespace_is_corpus() -> None:
    assert TatoebaSource.namespace == "corpus"


def test_yields_documents_with_translation_metadata(tmp_path: Path) -> None:
    tsv = tmp_path / "tatoeba.tsv"
    _write_tsv(
        tsv,
        [
            "Привіт.\tHello.",
            "Як справи?\tHow are you?",
        ],
    )
    src = TatoebaSource(tsv)
    docs = list(src.load())

    assert len(docs) == 2
    assert docs[0].text == "Привіт."
    assert docs[0].metadata == {"translation_en": "Hello.", "lang": "uk"}
    assert docs[1].text == "Як справи?"
    assert docs[1].metadata["translation_en"] == "How are you?"


def test_skips_blank_and_malformed_lines(tmp_path: Path) -> None:
    tsv = tmp_path / "tatoeba.tsv"
    _write_tsv(
        tsv,
        [
            "Перше речення.\tFirst sentence.",
            "",  # blank
            "no tab here",  # missing tab
            "\tonly english",  # empty uk side
            "Друге речення.\tSecond sentence.",
        ],
    )
    src = TatoebaSource(tsv)
    docs = list(src.load())

    assert [d.text for d in docs] == ["Перше речення.", "Друге речення."]


def test_only_first_tab_splits(tmp_path: Path) -> None:
    """English translations may contain tabs in pathological data; we only
    split on the *first* tab, so the rest of the line stays in en."""
    tsv = tmp_path / "tatoeba.tsv"
    tsv.write_text("укр\teng with\textra tabs\n", encoding="utf-8")
    src = TatoebaSource(tsv)
    docs = list(src.load())

    assert len(docs) == 1
    assert docs[0].text == "укр"
    assert docs[0].metadata["translation_en"] == "eng with\textra tabs"
