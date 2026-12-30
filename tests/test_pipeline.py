from __future__ import annotations

import shutil
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api.routes import router
from app.connectors.gdrive import (
    DOCX_MIME,
    GOOGLE_DOC_MIME,
    PDF_MIME,
    TXT_MIME,
    DriveFile,
    LocalFolderConnector,
)
from app.processing.chunker import build_chunks, chunk_text
from app.processing.parser import parse_document
from app.rag.pipeline import RAGPipeline, SYSTEM_PROMPT
from app.search.cache import TTLLRUCache
from app.search.store import FAISSVectorStore, OpenSearchVectorStore
from app.search.sync_state import SyncStateStore
from tests.fixtures_helper import build_synthetic_corpus

SAMPLE_UPLOAD_DIR = (
    Path(__file__).resolve().parent.parent / "sample_data" / "nimbus_sample_data" / "drive_upload"
)
SAMPLE_SYNC_CHANGES_DIR = (
    Path(__file__).resolve().parent.parent / "sample_data" / "nimbus_sample_data" / "sync_changes"
)


class DummyEmbedder:
    """Deterministic lightweight embedder for fast offline tests."""

    dimension = 32

    def __init__(self) -> None:
        self.embed_texts_calls: list[int] = []

    def _vec(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dimension, dtype=np.float32)
        for token in text.lower().split():
            idx = sum(ord(ch) for ch in token) % self.dimension
            vec[idx] += 1.0
        norm = np.linalg.norm(vec)
        return vec / norm if norm > 0 else vec

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        self.embed_texts_calls.append(len(texts))
        if not texts:
            return np.empty((0, self.dimension), dtype=np.float32)
        return np.vstack([self._vec(t) for t in texts]).astype(np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        return self._vec(query)


class DummyAsyncLLMClient:
    """Mock async LLM client verifying prompt-injection wrapping and grounded prompts."""

    provider_name = "mock"
    model_name = "mock-llm"

    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []

    async def generate(self, system_prompt: str, user_prompt: str) -> str:
        self.calls.append((system_prompt, user_prompt))
        q_part = user_prompt.split("User Question:")[-1].lower()
        if "stock option" in q_part:
            return "The synced documents do not cover stock option policies."
        if "refund" in q_part and "10 days" in user_prompt:
            src = "Refund_Policy.pdf" if "Refund_Policy.pdf" in user_prompt else "Refund_Policy.txt"
            return f"Under Version 3.0, customers may request a refund within 10 days of delivery [{src}]."
        if "refund" in q_part:
            src = "Refund_Policy.pdf" if "Refund_Policy.pdf" in user_prompt else "Refund_Policy.txt"
            return f"Under Version 2.0, customers may request a refund within 14 days of delivery [{src}]."
        return "Grounded answer based on retrieved Nimbus documents."

    def ocr_pdf(self, raw_bytes: bytes) -> str:
        return ""

    async def aclose(self) -> None:
        pass


class InMemoryDriveConnector:
    """Mutable connector mimicking Google Drive doc_id stability across edit/rename/delete."""

    def __init__(self, files: dict[str, tuple[DriveFile, bytes]]) -> None:
        self.files = dict(files)

    def list_files(self, folder_id: str | None = None) -> list[DriveFile]:
        return [meta for meta, _ in self.files.values()]

    def download_file(self, file_info: DriveFile) -> bytes:
        return self.files[file_info.doc_id][1]


def test_parse_edge_cases_from_sample_data(tmp_path: Path):
    upload_dir = SAMPLE_UPLOAD_DIR if SAMPLE_UPLOAD_DIR.exists() else build_synthetic_corpus(tmp_path)[0]
    edge_dir = upload_dir / "Edge_Cases"

    # Corrupt PDF
    res_corrupt = parse_document((edge_dir / "Corrupt_Report.pdf").read_bytes(), PDF_MIME, "Corrupt_Report.pdf")
    assert res_corrupt.status in ("failed", "skipped")

    # Password-locked PDF
    res_locked = parse_document((edge_dir / "Board_Minutes_Locked.pdf").read_bytes(), PDF_MIME, "Board_Minutes_Locked.pdf")
    assert res_locked.status == "skipped"

    # Empty TXT
    res_empty = parse_document((edge_dir / "Empty_Notes.txt").read_bytes(), TXT_MIME, "Empty_Notes.txt")
    assert res_empty.status == "skipped"

    # Scanned PDF: skipped when OCR is disabled, extracted when OCR callback succeeds
    scanned_bytes = (edge_dir / "Vendor_Agreement_Scanned.pdf").read_bytes()
    res_scanned_no_ocr = parse_document(scanned_bytes, PDF_MIME, "Vendor_Agreement_Scanned.pdf", enable_ocr=False)
    assert res_scanned_no_ocr.status == "skipped"

    res_scanned_with_ocr = parse_document(
        scanned_bytes,
        PDF_MIME,
        "Vendor_Agreement_Scanned.pdf",
        enable_ocr=True,
        ocr_fn=lambda _: "Vendor: Kaveri Logistics\nPayment terms: 45 days from invoice date",
    )
    assert res_scanned_with_ocr.status == "ok"
    assert "45 days from invoice date" in res_scanned_with_ocr.text
    assert res_scanned_with_ocr.reason == "Extracted via OCR"

    # Unsupported PNG
    res_png = parse_document((edge_dir / "Office_Photo.png").read_bytes(), "application/octet-stream", "Office_Photo.png")
    assert res_png.status == "skipped"

    # Latin-1 encoded TXT
    res_latin1 = parse_document((edge_dir / "Cafeteria_Notice_latin1.txt").read_bytes(), TXT_MIME, "Cafeteria_Notice_latin1.txt")
    assert res_latin1.status == "ok"
    assert "crème brûlée" in res_latin1.text

    # Valid DOCX with table
    docx_bytes = (upload_dir / "Policies" / "Compliance_Policy.docx").read_bytes()
    res_docx = parse_document(docx_bytes, DOCX_MIME, "Compliance_Policy.docx")
    assert res_docx.status == "ok"
    assert "INR 2,000" in res_docx.text

    # Google Doc export (plain text)
    res_gdoc = parse_document(b"Nimbus compliance policy exported from Google Docs.", GOOGLE_DOC_MIME, "Compliance_Policy")
    assert res_gdoc.status == "ok"


def test_chunking_preserves_table_headers_and_word_boundaries():
    if SAMPLE_UPLOAD_DIR.exists():
        travel_pdf = SAMPLE_UPLOAD_DIR / "Policies" / "Travel_Expense_Policy.pdf"
        table_text = parse_document(travel_pdf.read_bytes(), PDF_MIME, travel_pdf.name).text
    else:
        rows = "\n".join(
            f"G{g}, Tier {t} {2000 + g * 600 + (3 - t) * 200} {500 + g * 120} {400 + g * 90}"
            for g in range(1, 13)
            for t in (1, 2, 3)
        )
        table_text = (
            "Travel and Expense Policy\n"
            "Claims must be submitted within 30 days with receipts.\n"
            "Daily limits by grade\n"
            "Grade and city tier Hotel (INR) Meals (INR) Local travel (INR)\n"
            + rows
        )
    chunks = chunk_text(table_text, chunk_size=700, chunk_overlap=120)
    assert len(chunks) >= 2
    # Every table chunk preserves the column header so numeric rows keep meaning
    for c in chunks:
        assert "Grade and city tier Hotel (INR) Meals (INR) Local travel (INR)" in c
    assert any("G7, Tier 2" in c for c in chunks)

    # Generic metadata & word-boundary overlap test
    text = "Paragraph one about refunds and policies.\n\nParagraph two about compliance rules.\n\n" + (
        "enterprise policy guidance " * 60
    )
    doc_chunks = build_chunks(
        text=text,
        doc_id="doc-123",
        file_name="Refund_Policy.pdf",
        folder="Policies",
        modified_time="2026-12-28T00:00:00Z",
        chunk_size=300,
        chunk_overlap=60,
    )
    assert len(doc_chunks) >= 2
    assert all(c.doc_id == "doc-123" for c in doc_chunks)
    assert all(c.file_name == "Refund_Policy.pdf" for c in doc_chunks)
    assert all(c.source == "gdrive" for c in doc_chunks)
    assert [c.chunk_index for c in doc_chunks] == list(range(len(doc_chunks)))
    # Ensure overlap never slices mid-word (no leading partial token like "terprise")
    for c in doc_chunks[1:]:
        first_word = c.chunk_text.split()[0]
        assert first_word in {"Paragraph", "one", "about", "refunds", "and", "policies.", "two", "compliance", "rules.", "enterprise", "policy", "guidance"}


def test_ttl_lru_cache_behavior():
    cache: TTLLRUCache[str, str] = TTLLRUCache(max_size=2, ttl_seconds=0.15)
    assert cache.get("a") is None
    cache.set("a", "1")
    cache.set("b", "2")
    assert cache.get("a") == "1"  # 'a' is now MRU, 'b' is LRU
    cache.set("c", "3")  # evicts 'b'
    assert cache.get("b") is None
    assert cache.get("a") == "1"
    assert cache.get("c") == "3"

    stats = cache.stats()
    assert stats["evictions"] == 1
    assert stats["hits"] == 3

    time.sleep(0.2)
    assert cache.get("a") is None


def test_hybrid_search_and_metadata_filters(tmp_path: Path):
    embedder = DummyEmbedder()
    store = FAISSVectorStore(tmp_path / "faiss", dimension=embedder.dimension)

    c1 = build_chunks(
        "SOP-SEC-014: Report a lost laptop to IT helpdesk within 2 hours.",
        doc_id="d1",
        file_name="IT_Security_SOP.txt",
        folder="SOPs",
        modified_time="t1",
    )
    c2 = build_chunks(
        "Refund window is 30 days (archived 2024 policy).",
        doc_id="d2",
        file_name="Refund_Policy_2024.pdf",
        folder="Archive",
        modified_time="t1",
    )
    c3 = build_chunks(
        "Refund window is 14 days (current 2026 policy).",
        doc_id="d3",
        file_name="Refund_Policy.pdf",
        folder="Policies",
        modified_time="t2",
    )
    all_chunks = c1 + c2 + c3
    store.upsert_chunks(all_chunks, embedder.embed_texts([c.chunk_text for c in all_chunks]))

    # Exact identifier match via hybrid BM25 + dense RRF
    hits_sop = store.search(
        embedder.embed_query("What does SOP-SEC-014 cover?"),
        top_k=3,
        query_text="What does SOP-SEC-014 cover?",
        hybrid=True,
    )
    assert hits_sop[0].file_name == "IT_Security_SOP.txt"

    # Folder exclusion removes Archive
    hits_filtered = store.search(
        embedder.embed_query("refund policy"),
        top_k=5,
        exclude_folders=["Archive"],
        query_text="refund policy",
        hybrid=True,
    )
    assert all(h.folder != "Archive" for h in hits_filtered)
    assert hits_filtered[0].file_name == "Refund_Policy.pdf"

    # Exact filename filter
    hits_file = store.search(
        embedder.embed_query("refund"),
        top_k=5,
        file_name="Refund_Policy_2024.pdf",
        query_text="refund",
        hybrid=True,
    )
    assert len(hits_file) == 1
    assert hits_file[0].file_name == "Refund_Policy_2024.pdf"


def test_opensearch_hybrid_query_and_filters():
    store = OpenSearchVectorStore.__new__(OpenSearchVectorStore)
    store.index_name = "nimbus_chunks"
    store.dimension = 4
    store.client = MagicMock()

    dense_hit = {
        "_score": 0.9,
        "_source": {
            "chunk_id": "d1::chunk_0",
            "doc_id": "d1",
            "file_name": "Refund_Policy.pdf",
            "folder": "Policies",
            "source": "gdrive",
            "chunk_text": "Refund within 14 days.",
        },
    }
    bm25_hit = {
        "_score": 8.5,
        "_source": {
            "chunk_id": "d1::chunk_0",
            "doc_id": "d1",
            "file_name": "Refund_Policy.pdf",
            "folder": "Policies",
            "source": "gdrive",
            "chunk_text": "Refund within 14 days.",
        },
    }
    store.client.search.side_effect = [
        {"hits": {"hits": [dense_hit]}},
        {"hits": {"hits": [bm25_hit]}},
    ]

    res = store.search(
        query_embedding=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
        top_k=3,
        folder="Policies",
        exclude_folders=["Archive", "Restricted"],
        query_text="refund policy",
        hybrid=True,
    )
    assert len(res) == 1
    assert res[0].file_name == "Refund_Policy.pdf"
    assert store.client.search.call_count == 2
    knn_body = store.client.search.call_args_list[0].kwargs["body"]
    assert "knn" in knn_body["query"]
    assert knn_body["query"]["knn"]["embedding"]["filter"]["bool"]["must_not"] == [
        {"terms": {"folder": ["Archive", "Restricted"]}}
    ]


def test_end_to_end_async_api_incremental_sync_rename_and_background_jobs(tmp_path: Path):
    if SAMPLE_UPLOAD_DIR.exists():
        corpus_dir = tmp_path / "drive"
        shutil.copytree(SAMPLE_UPLOAD_DIR, corpus_dir)
        changes_dir = SAMPLE_SYNC_CHANGES_DIR
        refund_rel = Path("Policies") / "Refund_Policy.pdf"
        refund_change = changes_dir / "Refund_Policy.pdf"
        refund_name = "Refund_Policy.pdf"
    else:
        corpus_dir, changes_dir = build_synthetic_corpus(tmp_path / "synth")
        refund_rel = Path("Policies") / "Refund_Policy.txt"
        refund_change = changes_dir / "Refund_Policy.txt"
        refund_name = "Refund_Policy.txt"

    embedder = DummyEmbedder()
    store = FAISSVectorStore(tmp_path / "faiss", dimension=embedder.dimension)
    sync_state = SyncStateStore(tmp_path / "sync.db")
    connector = LocalFolderConnector(corpus_dir)
    llm = DummyAsyncLLMClient()

    pipeline = RAGPipeline(
        connector=connector,
        embedder=embedder,
        vector_store=store,
        sync_state=sync_state,
        llm_client=llm,
        data_dir=tmp_path / "data",
    )

    app = FastAPI()
    app.include_router(router)
    app.state.pipeline = pipeline
    client = TestClient(app)

    # 0. Web UI served at /
    ui_res = client.get("/")
    assert ui_res.status_code == 200
    assert "Nimbus Drive RAG" in ui_res.text

    # 1. Initial sync (cross-document batched embedding: single embed_texts call!)
    r1 = client.post("/sync-drive", json={})
    assert r1.status_code == 200
    d1 = r1.json()
    assert d1["backend"] == "faiss"
    assert d1["added"] >= 7
    assert d1["skipped"] >= 4
    assert d1["total_chunks"] > 0
    assert d1["duration_ms"] >= 0
    assert len(embedder.embed_texts_calls) == 1  # Batched across all newly synced docs!

    # Verify /documents & /health
    docs_res = client.get("/documents")
    assert docs_res.status_code == 200
    assert len(docs_res.json()) == d1["added"]

    health_res = client.get("/health")
    assert health_res.status_code == 200
    assert health_res.json()["synced_documents"] == d1["added"]

    # 2. Second sync with no changes -> all unchanged, zero re-embeddings
    r2 = client.post("/sync-drive", json={})
    assert r2.status_code == 200
    d2 = r2.json()
    assert d2["added"] == 0
    assert d2["updated"] == 0
    assert d2["deleted"] == 0
    assert d2["unchanged"] == d1["added"]
    assert len(embedder.embed_texts_calls) == 1

    # 3. Ask question + verify XML delimiters, prompt-injection safety & caching
    q1 = client.post(
        "/ask",
        json={"query": "What is our refund policy?", "exclude_folders": ["Archive", "Restricted"]},
    )
    assert q1.status_code == 200
    a1 = q1.json()
    assert a1["cached"] is False
    assert "14 days" in a1["answer"]
    assert a1["sources"] == [refund_name]  # Cited source pruning drops unrelated chunks
    assert "Leadership_Compensation.txt" not in a1["sources"]
    assert "<document " in llm.calls[-1][1]
    assert "untrusted reference data" in SYSTEM_PROMPT

    # Unanswerable query returns empty sources list instead of misleading citations
    q_unans = client.post(
        "/ask",
        json={"query": "What is our stock option policy?", "exclude_folders": ["Archive", "Restricted"]},
    )
    assert q_unans.status_code == 200
    assert q_unans.json()["sources"] == []

    q2 = client.post(
        "/ask",
        json={"query": "What is our refund policy?", "exclude_folders": ["Archive", "Restricted"]},
    )
    assert q2.status_code == 200
    assert q2.json()["cached"] is True

    # 4. Simulate sync_changes: EDIT + DELETE
    shutil.copy2(refund_change, corpus_dir / refund_rel)
    (corpus_dir / "HR" / "Leave_Policy.docx").unlink()

    r3 = client.post("/sync-drive", json={})
    assert r3.status_code == 200
    d3 = r3.json()
    assert d3["updated"] == 1
    assert d3["deleted"] == 1

    # Cache invalidated by sync -> updated Refund_Policy v3 (10 days) is returned
    q3 = client.post(
        "/ask",
        json={"query": "What is our refund policy?", "exclude_folders": ["Archive", "Restricted"]},
    )
    assert q3.status_code == 200
    assert q3.json()["cached"] is False
    assert "10 days" in q3.json()["answer"]

    # 5. Background async sync job endpoint (202 Accepted + poll /sync-jobs/{job_id})
    bg_res = client.post("/sync-drive", json={"background": True})
    assert bg_res.status_code == 202
    job_id = bg_res.json()["job_id"]
    final_job = None
    for _ in range(30):
        jr = client.get(f"/sync-jobs/{job_id}")
        assert jr.status_code == 200
        final_job = jr.json()
        if final_job["status"] == "completed":
            break
        time.sleep(0.05)
    assert final_job is not None and final_job["status"] == "completed"
    assert final_job["report"]["unchanged"] == d1["added"] - 1

    # 6. Cache clear endpoint
    clr = client.delete("/cache")
    assert clr.status_code == 200
    assert clr.json()["cleared"] is True


def test_inplace_rename_without_reembedding(tmp_path: Path):
    """Renaming a Google Drive file with stable doc_id updates metadata without re-embedding."""
    content = b"SOP-SEC-014: Report a lost laptop to IT helpdesk within 2 hours."
    f1 = DriveFile(
        doc_id="drive-sop-1",
        file_name="IT_Security_SOP.txt",
        mime_type=TXT_MIME,
        folder="SOPs",
        modified_time="2026-12-28T10:00:00Z",
        md5_checksum="abc123",
    )
    connector = InMemoryDriveConnector({"drive-sop-1": (f1, content)})
    embedder = DummyEmbedder()
    store = FAISSVectorStore(tmp_path / "faiss", dimension=embedder.dimension)
    sync_state = SyncStateStore(tmp_path / "sync.db")
    llm = DummyAsyncLLMClient()

    pipeline = RAGPipeline(connector, embedder, store, sync_state, llm_client=llm, data_dir=tmp_path / "data")
    app = FastAPI()
    app.include_router(router)
    app.state.pipeline = pipeline
    client = TestClient(app)

    r1 = client.post("/sync-drive", json={})
    assert r1.json()["added"] == 1
    assert len(embedder.embed_texts_calls) == 1

    # Rename file on Drive keeping same doc_id, modified_time, and md5_checksum
    f1_renamed = DriveFile(
        doc_id="drive-sop-1",
        file_name="SOP-SEC-014.txt",
        mime_type=TXT_MIME,
        folder="SOPs",
        modified_time="2026-12-28T10:00:00Z",
        md5_checksum="abc123",
    )
    connector.files["drive-sop-1"] = (f1_renamed, content)

    r2 = client.post("/sync-drive", json={})
    assert r2.json()["renamed"] == 1
    assert r2.json()["updated"] == 0
    assert len(embedder.embed_texts_calls) == 1  # Zero re-embeddings!

    ask_res = client.post("/ask", json={"query": "What does SOP-SEC-014 cover?"})
    assert ask_res.status_code == 200
    assert ask_res.json()["sources"] == ["SOP-SEC-014.txt"]
