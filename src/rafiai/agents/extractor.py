"""
1. Extractor / Structurer Agent (Local-First & 100% Free).

Cleans raw text noise without altering facts, reads local files (.txt, .md,
.csv, .json, .pdf), segments long content with sentence-overlap chunking into
traceable sections (S1, S2, ...) with verbatim quotes and atomic facts.
"""

from __future__ import annotations

import json
from pathlib import Path
import re

from rafiai.agents.schemas import ContextSection, ExtractedContext


SUPPORTED_EXTENSIONS = {".txt", ".md", ".csv", ".json", ".pdf"}

_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\ufeff\u200b]")
_DECORATIVE_LINE_RE = re.compile(r"^\s*[-=*_~/\\|#]{3,}\s*$")
_HEADING_RE = re.compile(r"^\s*#{1,6}\s+(.+?)\s*$")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def read_file_text(file_path: Path) -> str:
    """
    Reads raw text from supported local files (.txt, .md, .csv, .json, .pdf).
    100% free and local (uses open-source `pypdf` for PDFs).
    """
    path = Path(file_path)
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"Knowledge file not found: {path}")

    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type '{suffix}'. Supported: {sorted(SUPPORTED_EXTENSIONS)}"
        )

    if suffix == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError as exc:
            raise ImportError(
                "PDF support requires the free open-source `pypdf` package (`pip install pypdf`)."
            ) from exc

        reader = PdfReader(str(path))
        pages: list[str] = []
        for page in reader.pages:
            extracted_page = page.extract_text() or ""
            if extracted_page.strip():
                pages.append(extracted_page.strip())
        return "\n\n".join(pages)

    raw_content = path.read_text(encoding="utf-8-sig", errors="replace")

    if suffix == ".json":
        try:
            parsed = json.loads(raw_content)
            return json.dumps(parsed, indent=2, ensure_ascii=False)
        except json.JSONDecodeError:
            return raw_content

    return raw_content


def clean_raw_text(raw_text: str) -> str:
    """
    Removes technical noise (control characters, decorative divider lines,
    excessive whitespace) while strictly preserving facts, numbers, dates,
    punctuation, and negations.
    """
    if not raw_text:
        return ""

    text = _CONTROL_CHARS_RE.sub("", raw_text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    cleaned_lines: list[str] = []
    previous_blank = False

    for raw_line in text.split("\n"):
        line = re.sub(r"[ \t]+", " ", raw_line).strip()

        if not line:
            if cleaned_lines and not previous_blank:
                cleaned_lines.append("")
            previous_blank = True
            continue

        if _DECORATIVE_LINE_RE.match(line):
            continue

        cleaned_lines.append(line)
        previous_blank = False

    while cleaned_lines and cleaned_lines[-1] == "":
        cleaned_lines.pop()

    return "\n".join(cleaned_lines)


def _split_into_sentences(block: str) -> list[str]:
    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(block) if s.strip()]
    return sentences if sentences else ([block.strip()] if block.strip() else [])


def _group_sentences(
    sentences: list[str],
    max_chars: int,
    overlap_sentences: int = 1,
) -> list[str]:
    """
    Groups adjacent sentences into focused chunks with optional sentence overlap
    so long documents/PDFs do not lose context across chunk boundaries.
    """
    if not sentences:
        return []

    chunks: list[str] = []
    index = 0
    total = len(sentences)
    overlap = max(0, overlap_sentences)

    while index < total:
        current: list[str] = []
        current_len = 0
        start_index = index

        while index < total:
            sentence = sentences[index]
            addition = len(sentence) + (1 if current else 0)
            if current and current_len + addition > max_chars:
                break
            current.append(sentence)
            current_len += addition
            index += 1

        chunks.append(" ".join(current))

        if index >= total:
            break

        # Step back by `overlap` sentences while always guaranteeing forward progress
        next_index = index - overlap
        if next_index <= start_index:
            next_index = index
        index = next_index

    return chunks


class TextExtractorAgent:
    """
    Deterministic Local-First Extractor / Structurer Agent ($0 cost).
    Guarantees 100% verbatim quotes and zero hallucinated facts.
    """

    def __init__(
        self,
        max_section_chars: int = 350,
        overlap_sentences: int = 1,
    ) -> None:
        self.max_section_chars = max(80, int(max_section_chars))
        self.overlap_sentences = max(0, int(overlap_sentences))

    def extract(
        self,
        raw_text: str,
        source: str = "",
        question: str | None = None,
    ) -> ExtractedContext:
        """
        Cleans `raw_text`, splits it into traceable sections with verbatim quotes
        and extracted atomic facts, and returns an ExtractedContext.
        """
        cleaned = clean_raw_text(raw_text)
        if not cleaned:
            return ExtractedContext(
                cleaned_text="",
                sections=[],
                metadata={
                    "section_count": 0,
                    "source": source,
                    "warnings": ["Input text is empty or contains only noise."],
                },
            )

        sections: list[ContextSection] = []
        current_topic = ""
        paragraph_buffer: list[str] = []
        prefix = f"{source}:" if source else ""

        def flush_paragraph() -> None:
            nonlocal paragraph_buffer
            if not paragraph_buffer:
                return
            joined = " ".join(paragraph_buffer).strip()
            paragraph_buffer = []
            if not joined:
                return

            sentences = _split_into_sentences(joined)
            if len(sentences) <= 4 and len(joined) <= self.max_section_chars * 2:
                grouped = sentences
            else:
                grouped = _group_sentences(
                    sentences,
                    max_chars=self.max_section_chars,
                    overlap_sentences=self.overlap_sentences,
                )

            for chunk in grouped:
                sec_id = f"{prefix}S{len(sections) + 1}"
                facts = _split_into_sentences(chunk)
                sections.append(
                    ContextSection(
                        id=sec_id,
                        topic=current_topic,
                        facts=facts,
                        quote=chunk,
                        source=source,
                    )
                )

        for line in cleaned.split("\n"):
            if not line:
                flush_paragraph()
                continue

            heading_match = _HEADING_RE.match(line)
            if heading_match:
                flush_paragraph()
                current_topic = heading_match.group(1).strip()
                continue

            paragraph_buffer.append(line)

        flush_paragraph()

        if not sections:
            return ExtractedContext(
                cleaned_text=cleaned,
                sections=[],
                metadata={
                    "section_count": 0,
                    "source": source,
                    "warnings": ["No factual content remained after removing headings/noise."],
                },
            )

        normalized_cleaned = "\n".join(section.quote for section in sections)

        return ExtractedContext(
            cleaned_text=normalized_cleaned,
            sections=sections,
            metadata={
                "section_count": len(sections),
                "source": source,
                "question_hint": question.strip() if question else None,
                "warnings": [],
            },
        )

    def extract_file(self, file_path: Path, source_name: str | None = None) -> ExtractedContext:
        """Reads a local .txt/.md/.csv/.json/.pdf file and extracts structured sections."""
        path = Path(file_path)
        raw_content = read_file_text(path)
        return self.extract(raw_content, source=source_name or path.name)
