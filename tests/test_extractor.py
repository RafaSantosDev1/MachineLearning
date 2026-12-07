"""
Unit tests for 1. Extractor / Structurer Agent (100% Free & Local).
"""

from __future__ import annotations

from pathlib import Path

import pytest

from rafiai.agents.extractor import TextExtractorAgent, clean_raw_text


def test_clean_raw_text_removes_noise_and_preserves_facts():
    noisy = (
        "\ufeff====\n"
        "The   company was founded in 2019.\t\t\n"
        "----\n\n\n"
        "It does NOT allow late submissions.\x00\n"
        "****\n"
    )
    cleaned = clean_raw_text(noisy)
    assert "====" not in cleaned
    assert "----" not in cleaned
    assert "****" not in cleaned
    assert "The company was founded in 2019." in cleaned
    assert "It does NOT allow late submissions." in cleaned


def test_extractor_produces_verbatim_quotes_and_topics():
    raw = (
        "# Office Policy\n"
        "The NovaTech office is located in Lisbon. It has 45 employees.\n\n"
        "# Benefits\n"
        "The office provides free coffee and tea."
    )
    extractor = TextExtractorAgent()
    ctx = extractor.extract(raw, source="handbook.txt")

    assert len(ctx.sections) == 3
    assert ctx.sections[0].id == "handbook.txt:S1"
    assert ctx.sections[0].topic == "Office Policy"
    assert ctx.sections[2].topic == "Benefits"

    for section in ctx.sections:
        assert section.quote in ctx.cleaned_text
        assert len(section.facts) >= 1


def test_extractor_handles_empty_and_noise_only_inputs():
    extractor = TextExtractorAgent()

    empty_ctx = extractor.extract("   \n\n  ")
    assert empty_ctx.sections == []
    assert len(empty_ctx.metadata["warnings"]) >= 1

    noise_ctx = extractor.extract("====\n----\n****\n")
    assert noise_ctx.sections == []
    assert len(noise_ctx.metadata["warnings"]) >= 1


def test_extractor_reads_local_markdown_and_rejects_unsupported_ext(tmp_path: Path):
    md_file = tmp_path / "notes.md"
    md_file.write_text("# Setup\nRun pytest locally for free.", encoding="utf-8")

    extractor = TextExtractorAgent()
    ctx = extractor.extract_file(md_file)
    assert len(ctx.sections) == 1
    assert ctx.sections[0].topic == "Setup"
    assert "pytest" in ctx.sections[0].quote

    bad_file = tmp_path / "binary.exe"
    bad_file.write_text("nope", encoding="utf-8")
    with pytest.raises(ValueError):
        extractor.extract_file(bad_file)
