from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from app.config import settings


@dataclass(frozen=True)
class DocumentChunk:
    """A normalized text chunk with provenance metadata."""

    chunk_id: str
    doc_id: str
    file_name: str
    folder: str
    source: str
    modified_time: str
    chunk_index: int
    chunk_text: str


def clean_text(text: str) -> str:
    """Normalize unicode, line endings, and excessive whitespace."""
    normalized = unicodedata.normalize("NFKC", text)
    normalized = normalized.replace("\r\n", "\n").replace("\r", "\n")
    # Remove null bytes and non-printable control chars except newline/tab
    normalized = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", normalized)
    # Collapse horizontal whitespace
    normalized = re.sub(r"[^\S\n]+", " ", normalized)
    # Strip trailing spaces on each line
    normalized = "\n".join(line.strip() for line in normalized.split("\n"))
    # Collapse 3+ consecutive newlines into 2
    normalized = re.sub(r"\n{3,}", "\n\n", normalized)
    return normalized.strip()


def _split_recursive(text: str, chunk_size: int, separators: tuple[str, ...]) -> list[str]:
    if len(text) <= chunk_size:
        return [text] if text else []

    if not separators:
        return [text[i : i + chunk_size] for i in range(0, len(text), chunk_size)]

    sep = separators[0]
    parts = text.split(sep)
    if len(parts) == 1:
        return _split_recursive(text, chunk_size, separators[1:])

    segments: list[str] = []
    current = ""
    for part in parts:
        candidate = f"{current}{sep}{part}" if current else part
        if len(candidate) <= chunk_size:
            current = candidate
        else:
            if current:
                segments.append(current)
            if len(part) > chunk_size:
                segments.extend(_split_recursive(part, chunk_size, separators[1:]))
                current = ""
            else:
                current = part
    if current:
        segments.append(current)
    return segments


def chunk_text(
    text: str,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> list[str]:
    """Split cleaned text into overlapping chunks preserving natural boundaries."""
    size = chunk_size or settings.chunk_size
    overlap = chunk_overlap if chunk_overlap is not None else settings.chunk_overlap

    cleaned = clean_text(text)
    if not cleaned:
        return []

    raw_segments = _split_recursive(cleaned, size, ("\n\n", "\n", ". ", " "))
    if overlap <= 0 or len(raw_segments) <= 1:
        return [seg.strip() for seg in raw_segments if seg.strip()]

    overlapped: list[str] = []
    for idx, seg in enumerate(raw_segments):
        seg = seg.strip()
        if not seg:
            continue
        if idx > 0 and overlapped:
            prev_tail = overlapped[-1][-overlap:].strip()
            # Avoid duplicating if tail is already at start or makes chunk huge
            if prev_tail and not seg.startswith(prev_tail):
                combined = f"{prev_tail} {seg}".strip()
                overlapped.append(combined)
                continue
        overlapped.append(seg)
    return overlapped


def build_chunks(
    text: str,
    doc_id: str,
    file_name: str,
    folder: str,
    modified_time: str,
    source: str = "gdrive",
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> list[DocumentChunk]:
    """Clean, split, and attach metadata to each chunk of a document."""
    segments = chunk_text(text, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    return [
        DocumentChunk(
            chunk_id=f"{doc_id}::chunk_{idx}",
            doc_id=doc_id,
            file_name=file_name,
            folder=folder,
            source=source,
            modified_time=modified_time,
            chunk_index=idx,
            chunk_text=segment,
        )
        for idx, segment in enumerate(segments)
    ]
