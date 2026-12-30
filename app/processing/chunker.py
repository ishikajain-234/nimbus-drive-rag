from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from app.config import settings

# Matches structural section headings like "Section 12: Learning" or Markdown "# Heading"
SECTION_HEADING_RE = re.compile(r"^(?:Section\s+\d+\s*:|#{1,6}\s+\S)")
# Matches standalone PDF page break labels ("Page 1", "Page 2")
PAGE_MARKER_RE = re.compile(r"^Page\s+\d+\s*$", re.IGNORECASE)
# Matches tabular data rows containing multiple numeric columns or pipe delimiters
TABLE_ROW_RE = re.compile(r"(?:^.+\|.+$)|(?:^.+?(?:\s+\d[\d,.]*){2,}\s*$)")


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
    """Normalize unicode, line endings, PDF page markers, and excessive whitespace."""
    normalized = unicodedata.normalize("NFKC", text)
    normalized = normalized.replace("\r\n", "\n").replace("\r", "\n")
    # Remove null bytes and non-printable control chars except newline/tab
    normalized = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", normalized)
    # Collapse horizontal whitespace
    normalized = re.sub(r"[^\S\n]+", " ", normalized)

    # Strip trailing spaces and drop standalone PDF page-number lines
    cleaned_lines: list[str] = []
    for line in normalized.split("\n"):
        stripped = line.strip()
        if PAGE_MARKER_RE.match(stripped):
            continue
        cleaned_lines.append(stripped)

    normalized = "\n".join(cleaned_lines)
    # Collapse 3+ consecutive newlines into 2
    normalized = re.sub(r"\n{3,}", "\n\n", normalized)
    return normalized.strip()


def _snap_overlap_boundary(prev_text: str, overlap: int) -> str:
    """Extract a clean tail of prev_text of up to `overlap` chars without cutting mid-word."""
    if overlap <= 0 or not prev_text:
        return ""
    if len(prev_text) <= overlap:
        return prev_text.strip()

    tail = prev_text[-overlap:]
    # Prefer snapping to a newline boundary inside the overlap window
    nl_idx = tail.find("\n")
    if 0 <= nl_idx < len(tail) - 10:
        return tail[nl_idx + 1 :].strip()

    # Otherwise snap to the next whitespace boundary so we never start mid-word
    first_char_idx = len(prev_text) - overlap
    if first_char_idx > 0 and not prev_text[first_char_idx - 1].isspace():
        ws_idx = tail.find(" ")
        if ws_idx != -1:
            return tail[ws_idx + 1 :].strip()

    return tail.strip()


def _detect_table_header(lines: list[str]) -> tuple[str | None, list[str]]:
    """Detect if a text block is predominantly a table and return (header_context, rows)."""
    non_empty = [ln for ln in lines if ln.strip()]
    if len(non_empty) < 4:
        return None, []

    row_flags = [bool(TABLE_ROW_RE.match(ln)) for ln in non_empty]
    if sum(row_flags) < 3:
        return None, []

    # Find first table row; the line immediately before it is typically the column header
    first_row_idx = row_flags.index(True)
    if first_row_idx == 0:
        # Pipe tables often match TABLE_ROW_RE on their header row too
        if "|" in non_empty[0]:
            return non_empty[0], non_empty[1:]
        return None, []

    # Capture optional title + column header (up to 2 non-table lines immediately preceding)
    header_start = max(0, first_row_idx - 2)
    header_lines = non_empty[header_start:first_row_idx]
    return "\n".join(header_lines), non_empty[first_row_idx:]


def _chunk_table_lines(header: str, rows: list[str], chunk_size: int, overlap_rows: int = 1) -> list[str]:
    """Chunk tabular rows along newline boundaries while repeating the column header."""
    prefix = f"{header}\n"
    max_body = max(120, chunk_size - len(prefix))

    chunks: list[str] = []
    current_rows: list[str] = []
    current_len = 0

    for row in rows:
        # Skip repeated header lines from multi-page PDF tables
        if row in header.splitlines():
            continue
        add_len = len(row) + (1 if current_rows else 0)
        if current_rows and current_len + add_len > max_body:
            chunks.append(prefix + "\n".join(current_rows))
            carry = current_rows[-overlap_rows:] if overlap_rows > 0 else []
            current_rows = list(carry)
            current_len = sum(len(r) for r in current_rows) + max(0, len(current_rows) - 1)
        current_rows.append(row)
        current_len += len(row) + (1 if len(current_rows) > 1 else 0)

    if current_rows:
        chunks.append(prefix + "\n".join(current_rows))
    return chunks


def _split_sections(cleaned: str) -> list[str]:
    """Split text on explicit structural section headings when present."""
    lines = cleaned.split("\n")
    sections: list[str] = []
    current: list[str] = []

    for line in lines:
        if SECTION_HEADING_RE.match(line) and current:
            block = "\n".join(current).strip()
            if block:
                sections.append(block)
            current = [line]
        else:
            current.append(line)

    if current:
        block = "\n".join(current).strip()
        if block:
            sections.append(block)

    return sections if len(sections) > 1 else [cleaned]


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
    """Split cleaned text into structure-aware overlapping chunks preserving headers & word boundaries."""
    size = chunk_size or settings.chunk_size
    overlap = chunk_overlap if chunk_overlap is not None else settings.chunk_overlap

    cleaned = clean_text(text)
    if not cleaned:
        return []

    # Fast path for documents that already fit cleanly in a single chunk
    if len(cleaned) <= size:
        return [cleaned]

    # Check if the document is structured around a multi-row table (e.g. expense/rate tables)
    all_lines = cleaned.split("\n")
    table_header, table_rows = _detect_table_header(all_lines)
    if table_header and table_rows:
        # Preserve any preamble before the table header in the first chunk
        header_first_line = table_header.splitlines()[0]
        non_empty = [ln for ln in all_lines if ln.strip()]
        hdr_pos = non_empty.index(header_first_line)
        preamble = "\n".join(non_empty[:hdr_pos]).strip()
        table_chunks = _chunk_table_lines(table_header, table_rows, chunk_size=size, overlap_rows=1)
        if preamble and table_chunks:
            if len(preamble) <= 220 or len(preamble) + 1 + len(table_chunks[0]) <= size + 160:
                table_chunks[0] = f"{preamble}\n{table_chunks[0]}"
            else:
                table_chunks.insert(0, preamble)
        return table_chunks

    # Section-aware splitting: keep explicit sections intact when possible
    sections = _split_sections(cleaned)
    if len(sections) > 1:
        raw_segments: list[str] = []
        current = ""
        for sec in sections:
            candidate = f"{current}\n\n{sec}" if current else sec
            if len(candidate) <= size:
                current = candidate
            else:
                if current:
                    raw_segments.append(current)
                if len(sec) > size:
                    raw_segments.extend(_split_recursive(sec, size, ("\n\n", "\n", ". ", " ")))
                    current = ""
                else:
                    current = sec
        if current:
            raw_segments.append(current)
    else:
        raw_segments = _split_recursive(cleaned, size, ("\n\n", "\n", ". ", " "))

    if overlap <= 0 or len(raw_segments) <= 1:
        return [seg.strip() for seg in raw_segments if seg.strip()]

    overlapped: list[str] = []
    for idx, seg in enumerate(raw_segments):
        seg = seg.strip()
        if not seg:
            continue
        if idx > 0 and overlapped:
            # Don't prepend previous section tail onto a brand-new explicit Section heading
            if not SECTION_HEADING_RE.match(seg):
                prev_tail = _snap_overlap_boundary(overlapped[-1], overlap)
                if prev_tail and not seg.startswith(prev_tail):
                    overlapped.append(f"{prev_tail} {seg}".strip())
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
