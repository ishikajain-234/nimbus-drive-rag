from __future__ import annotations

import io
import logging
import shutil
from collections.abc import Callable
from dataclasses import dataclass

import chardet
from docx import Document as DocxDocument
from pypdf import PdfReader
from pypdf.errors import FileNotDecryptedError, PdfReadError

from app.config import settings
from app.connectors.gdrive import (
    CSV_MIME,
    DOCX_MIME,
    GOOGLE_DOC_MIME,
    GOOGLE_SHEET_MIME,
    GOOGLE_SLIDES_MIME,
    MD_MIME,
    PDF_MIME,
    TXT_MIME,
)

logger = logging.getLogger(__name__)

TEXT_MIMES = {
    TXT_MIME,
    MD_MIME,
    CSV_MIME,
    GOOGLE_DOC_MIME,
    GOOGLE_SHEET_MIME,
    GOOGLE_SLIDES_MIME,
}
TEXT_EXTENSIONS = (".txt", ".md", ".csv")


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


def _try_tesseract_pdf_ocr(raw_bytes: bytes) -> str:
    """Run local Tesseract OCR on scanned PDFs when pytesseract + tesseract are installed."""
    if not shutil.which("tesseract"):
        return ""
    try:
        import pytesseract  # type: ignore[import-not-found]
    except ImportError:
        return ""

    texts: list[str] = []
    # Strategy 1: Render pages via pdf2image if available
    try:
        from pdf2image import convert_from_bytes  # type: ignore[import-not-found]

        images = convert_from_bytes(raw_bytes, dpi=200)
        for img in images:
            text = pytesseract.image_to_string(img).strip()
            if text:
                texts.append(text)
        if texts:
            return "\n\n".join(texts)
    except Exception:
        pass

    # Strategy 2: Extract embedded raster images directly via pypdf + Pillow
    try:
        from PIL import Image  # type: ignore[import-not-found]

        reader = PdfReader(io.BytesIO(raw_bytes))
        for page in reader.pages:
            for image_file in page.images:
                img = Image.open(io.BytesIO(image_file.data))
                text = pytesseract.image_to_string(img).strip()
                if text:
                    texts.append(text)
    except Exception as exc:
        logger.debug("Embedded image OCR fallback skipped: %s", exc)

    return "\n\n".join(texts).strip()


def _extract_pdf_text(
    raw_bytes: bytes,
    enable_ocr: bool | None = None,
    ocr_fn: Callable[[bytes], str] | None = None,
) -> ParseResult:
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
    if full_text:
        return ParseResult(status="ok", text=full_text)

    # Scanned / image-only PDF: attempt OCR fallback if enabled
    use_ocr = settings.enable_ocr if enable_ocr is None else enable_ocr
    if use_ocr:
        ocr_text = ""
        if ocr_fn is not None:
            try:
                ocr_text = (ocr_fn(raw_bytes) or "").strip()
            except Exception as exc:
                logger.warning("Custom OCR callback failed: %s", exc)
        if not ocr_text:
            ocr_text = _try_tesseract_pdf_ocr(raw_bytes)
        if ocr_text:
            return ParseResult(status="ok", text=ocr_text, reason="Extracted via OCR")

    return ParseResult(
        status="skipped",
        reason="No extractable text found (likely a scanned/image-only PDF)",
    )


def _extract_docx_text(raw_bytes: bytes) -> ParseResult:
    try:
        doc = DocxDocument(io.BytesIO(raw_bytes))
    except Exception as exc:
        return ParseResult(status="failed", reason=f"DOCX open error: {exc}")

    parts: list[str] = []
    for para in doc.paragraphs:
        if para.text.strip():
            parts.append(para.text.strip())

    for table in doc.tables:
        table_lines: list[str] = []
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if cells:
                table_lines.append(" | ".join(cells))
        if table_lines:
            parts.append("\n".join(table_lines))

    full_text = "\n\n".join(parts).strip()
    if not full_text:
        return ParseResult(status="skipped", reason="Empty DOCX document")
    return ParseResult(status="ok", text=full_text)


def parse_document(
    raw_bytes: bytes,
    mime_type: str,
    file_name: str = "",
    enable_ocr: bool | None = None,
    ocr_fn: Callable[[bytes], str] | None = None,
) -> ParseResult:
    """Extract plain text from supported document bytes, handling edge cases safely."""
    if not raw_bytes:
        return ParseResult(status="skipped", reason="Empty file (0 bytes)")

    lower_name = file_name.lower()

    if mime_type == PDF_MIME or (mime_type == "application/octet-stream" and lower_name.endswith(".pdf")):
        return _extract_pdf_text(raw_bytes, enable_ocr=enable_ocr, ocr_fn=ocr_fn)

    if mime_type == DOCX_MIME or (mime_type == "application/octet-stream" and lower_name.endswith(".docx")):
        return _extract_docx_text(raw_bytes)

    if mime_type in TEXT_MIMES or lower_name.endswith(TEXT_EXTENSIONS):
        text = _decode_text_bytes(raw_bytes).strip()
        if not text:
            return ParseResult(status="skipped", reason="Empty text document")
        return ParseResult(status="ok", text=text)

    return ParseResult(status="skipped", reason=f"Unsupported MIME type: {mime_type}")
