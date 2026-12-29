from __future__ import annotations

import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.api.routes import router
from app.connectors.gdrive import (
    DOCX_MIME,
    GOOGLE_DOC_MIME,
    PDF_MIME,
    TXT_MIME,
    LocalFolderConnector,
)
from app.processing.chunker import build_chunks
from app.processing.parser import parse_document
from app.rag.pipeline import RAGPipeline
from app.search.store import FAISSVectorStore
from app.search.sync_state import SyncStateStore
from fastapi import FastAPI

SAMPLE_UPLOAD_DIR = Path(__file__).resolve().parent.parent / "sample_data" / "nimbus_sample_data" / "drive_upload"
SAMPLE_SYNC_CHANGES_DIR = Path(__file__).resolve().parent.parent / "sample_data" / "nimbus_sample_data" / "sync_changes"


class DummyEmbedder:
    """Deterministic lightweight embedder for fast offline tests."""

    dimension = 16

    def _vec(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dimension, dtype=np.float32)
        for token in text.lower().split():
            idx = sum(ord(ch) for ch in token) % self.dimension
            vec[idx] += 1.0
        norm = np.linalg.norm(vec)
        return vec / norm if norm > 0 else vec

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, self.dimension), dtype=np.float32)
        return np.vstack([self._vec(t) for t in texts]).astype(np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        return self._vec(query)


class DummyLLMClient:
    """Mock google-genai Client returning grounded text from prompt context."""

    def __init__(self) -> None:
        self.calls: list[dict] = []
        self.interactions = self

    def create(self, **kwargs) -> SimpleNamespace:
        self.calls.append(kwargs)
        prompt = kwargs.get("input", "")
        if "stock option" in prompt.lower():
            return SimpleNamespace(output_text="The provided documents do not cover stock option policies.")
        return SimpleNamespace(output_text="Grounded answer based on retrieved Nimbus documents.")


def test_parse_edge_cases_from_sample_data():
    if not SAMPLE_UPLOAD_DIR.exists():
        pytest.skip("sample_data not present")

    edge_dir = SAMPLE_UPLOAD_DIR / "Edge_Cases"

    # Corrupt PDF
    res_corrupt = parse_document((edge_dir / "Corrupt_Report.pdf").read_bytes(), PDF_MIME, "Corrupt_Report.pdf")
    assert res_corrupt.status in ("failed", "skipped")

    # Password-locked PDF
    res_locked = parse_document((edge_dir / "Board_Minutes_Locked.pdf").read_bytes(), PDF_MIME, "Board_Minutes_Locked.pdf")
    assert res_locked.status == "skipped"

    # Empty TXT
    res_empty = parse_document((edge_dir / "Empty_Notes.txt").read_bytes(), TXT_MIME, "Empty_Notes.txt")
    assert res_empty.status == "skipped"

    # Scanned PDF (no extractable text)
    res_scanned = parse_document((edge_dir / "Vendor_Agreement_Scanned.pdf").read_bytes(), PDF_MIME, "Vendor_Agreement_Scanned.pdf")
    assert res_scanned.status == "skipped"

    # Unsupported PNG
    res_png = parse_document((edge_dir / "Office_Photo.png").read_bytes(), "application/octet-stream", "Office_Photo.png")
    assert res_png.status == "skipped"

    # Latin-1 encoded TXT
    res_latin1 = parse_document((edge_dir / "Cafeteria_Notice_latin1.txt").read_bytes(), TXT_MIME, "Cafeteria_Notice_latin1.txt")
    assert res_latin1.status == "ok"
    assert len(res_latin1.text) > 0

    # Valid DOCX
    docx_bytes = (SAMPLE_UPLOAD_DIR / "Policies" / "Compliance_Policy.docx").read_bytes()
    res_docx = parse_document(docx_bytes, DOCX_MIME, "Compliance_Policy.docx")
    assert res_docx.status == "ok"
    assert len(res_docx.text) > 100

    # Google Doc export (plain text)
    res_gdoc = parse_document(b"Nimbus compliance policy exported from Google Docs.", GOOGLE_DOC_MIME, "Compliance_Policy")
    assert res_gdoc.status == "ok"


def test_chunking_attaches_metadata():
    text = "Paragraph one about refunds.\n\nParagraph two about compliance.\n\n" + ("word " * 200)
    chunks = build_chunks(
        text=text,
        doc_id="doc-123",
        file_name="Refund_Policy.pdf",
        folder="Policies",
        modified_time="2026-12-28T00:00:00Z",
        chunk_size=300,
        chunk_overlap=50,
    )
    assert len(chunks) >= 2
    assert all(c.doc_id == "doc-123" for c in chunks)
    assert all(c.file_name == "Refund_Policy.pdf" for c in chunks)
    assert all(c.source == "gdrive" for c in chunks)
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))


def test_end_to_end_api_and_incremental_sync(tmp_path: Path):
    if not SAMPLE_UPLOAD_DIR.exists():
        pytest.skip("sample_data not present")

    corpus_dir = tmp_path / "drive"
    shutil.copytree(SAMPLE_UPLOAD_DIR, corpus_dir)

    embedder = DummyEmbedder()
    store = FAISSVectorStore(tmp_path / "faiss", dimension=embedder.dimension)
    sync_state = SyncStateStore(tmp_path / "sync.db")
    connector = LocalFolderConnector(corpus_dir)
    llm = DummyLLMClient()

    pipeline = RAGPipeline(
        connector=connector,
        embedder=embedder,
        vector_store=store,
        sync_state=sync_state,
        llm_client=llm,  # type: ignore[arg-type]
    )

    app = FastAPI()
    app.include_router(router)
    app.state.pipeline = pipeline
    client = TestClient(app)

    # 0. Web UI served at /
    ui_res = client.get("/")
    assert ui_res.status_code == 200
    assert "Nimbus Drive RAG" in ui_res.text

    # 1. Initial sync
    r1 = client.post("/sync-drive", json={})
    assert r1.status_code == 200
    d1 = r1.json()
    assert d1["backend"] == "faiss"
    assert d1["added"] >= 7
    assert d1["skipped"] >= 4  # locked, empty, scanned, png
    assert d1["total_chunks"] > 0

    # 2. Second sync with no changes -> all unchanged
    r2 = client.post("/sync-drive", json={})
    assert r2.status_code == 200
    d2 = r2.json()
    assert d2["added"] == 0
    assert d2["updated"] == 0
    assert d2["deleted"] == 0
    assert d2["unchanged"] == d1["added"]

    # 3. Ask question + verify caching
    q1 = client.post("/ask", json={"query": "What is our refund policy?", "exclude_folders": ["Archive", "Restricted"]})
    assert q1.status_code == 200
    a1 = q1.json()
    assert a1["cached"] is False
    assert len(a1["sources"]) >= 1
    assert "Leadership_Compensation.txt" not in a1["sources"]

    q2 = client.post("/ask", json={"query": "What is our refund policy?", "exclude_folders": ["Archive", "Restricted"]})
    assert q2.status_code == 200
    assert q2.json()["cached"] is True

    # 4. Simulate sync_changes: EDIT + DELETE
    shutil.copy2(SAMPLE_SYNC_CHANGES_DIR / "Refund_Policy.pdf", corpus_dir / "Policies" / "Refund_Policy.pdf")
    (corpus_dir / "HR" / "Leave_Policy.docx").unlink()

    r3 = client.post("/sync-drive", json={})
    assert r3.status_code == 200
    d3 = r3.json()
    assert d3["updated"] == 1
    assert d3["deleted"] == 1
