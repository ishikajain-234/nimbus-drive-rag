from __future__ import annotations

import io
import logging
from dataclasses import dataclass

import chardet
from docx import Document as DocxDocument
from pypdf import PdfReader
from pypdf.errors import FileNotDecryptedError, PdfReadError

from app.connectors.gdrive import (
    DOCX_MIME,
    GOOGLE_DOC_MIME,
    PDF_MIME,
    TXT_MIME,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ParseResult:
    """Outcome of extracting text from a raw document."""

    status: str  # "ok" | "skipped" | "failed"
    text: str = ""
    reason: str = ""


def _decode_text_bytes(raw_bytes: bytes) -> str:
    """Decode text bytes using UTF-8 first, then chardet/latin-1 fallback."""
    for encoding in ("utf-8-sig", "utf-8"):
        try:
            return raw_bytes.decode(encoding)
        except UnicodeDecodeError:
            pass

    detected = chardet.detect(raw_bytes)
    candidate = detected.get("encoding") or "latin-1"
    try:
        return raw_bytes.decode(candidate)
    except (UnicodeDecodeError, LookupError):
        return raw_bytes.decode("latin-1", errors="replace")


def _extract_pdf_text(raw_bytes: bytes) -> ParseResult:
    try:
        reader = PdfReader(io.BytesIO(raw_bytes))
    except PdfReadError as exc:
        return ParseResult(status="failed", reason=f"Corrupt or unreadable PDF: {exc}")
    except Exception as exc:
        return ParseResult(status="failed", reason=f"PDF open error: {exc}")

    if reader.is_encrypted:
        try:
            if reader.decrypt("") == 0:
                return ParseResult(status="skipped", reason="Password-protected PDF")
        except Exception:
            return ParseResult(status="skipped", reason="Password-protected PDF")

    pages_text: list[str] = []
    try:
        for page in reader.pages:
            extracted = page.extract_text() or ""
            if extracted.strip():
                pages_text.append(extracted)
    except FileNotDecryptedError:
        return ParseResult(status="skipped", reason="Password-protected PDF")
    except Exception as exc:
        return ParseResult(status="failed", reason=f"PDF extraction error: {exc}")

    full_text = "\n\n".join(pages_text).strip()
    if not full_text:
        return ParseResult(
            status="skipped",
            reason="No extractable text found (likely a scanned/image-only PDF)",
        )
    return ParseResult(status="ok", text=full_text)


def _extract_docx_text(raw_bytes: bytes) -> ParseResult:
    try:
        doc = DocxDocument(io.BytesIO(raw_bytes))
    except Exception as exc:
        return ParseResult(status="failed", reason=f"DOCX open error: {exc}")

    parts: list[str] = []
    for para in doc.paragraphs:
        if para.text.strip():
            parts.append(para.text)

    for table in doc.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if cells:
                parts.append(" | ".join(cells))

    full_text = "\n\n".join(parts).strip()
    if not full_text:
        return ParseResult(status="skipped", reason="Empty DOCX document")
    return ParseResult(status="ok", text=full_text)


def parse_document(raw_bytes: bytes, mime_type: str, file_name: str = "") -> ParseResult:
    """Extract plain text from supported document bytes, handling edge cases safely."""
    if not raw_bytes:
        return ParseResult(status="skipped", reason="Empty file (0 bytes)")

    lower_name = file_name.lower()

    if mime_type == PDF_MIME or (mime_type == "application/octet-stream" and lower_name.endswith(".pdf")):
        return _extract_pdf_text(raw_bytes)

    if mime_type == DOCX_MIME or (mime_type == "application/octet-stream" and lower_name.endswith(".docx")):
        return _extract_docx_text(raw_bytes)

    if mime_type in (TXT_MIME, GOOGLE_DOC_MIME) or lower_name.endswith(".txt"):
        text = _decode_text_bytes(raw_bytes).strip()
        if not text:
            return ParseResult(status="skipped", reason="Empty text document")
        return ParseResult(status="ok", text=text)

    return ParseResult(status="skipped", reason=f"Unsupported MIME type: {mime_type}")
