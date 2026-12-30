"""End-to-end RAG benchmark and sample query runner for Nimbus Drive RAG.

Runs the full async pipeline (ingestion, table/section-aware chunking, batched
BAAI/bge-small-en-v1.5 embeddings, hybrid k-NN + BM25 RRF retrieval, metadata
filtering, LRU+TTL caching, and incremental EDIT/RENAME/DELETE sync) against
sample_data/nimbus_sample_data/.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import tempfile
from pathlib import Path

from app.config import settings
from app.connectors.gdrive import DriveFile, LocalFolderConnector
from app.embedding.embedder import Embedder
from app.rag.llm import GeminiLLMClient, OpenAICompatibleLLMClient
from app.rag.pipeline import RAGPipeline
from app.search.store import FAISSVectorStore
from app.search.sync_state import SyncStateStore

ROOT = Path(__file__).resolve().parent.parent
SAMPLE_UPLOAD_DIR = ROOT / "sample_data" / "nimbus_sample_data" / "drive_upload"
SAMPLE_SYNC_CHANGES_DIR = ROOT / "sample_data" / "nimbus_sample_data" / "sync_changes"

SAMPLE_QUERIES = [
    ("What is our refund policy?", ["Archive", "Restricted"], None),
    ("What are our company policies on compliance?", ["Archive", "Restricted"], None),
    ("How many earned leaves does an intern get?", ["Archive", "Restricted"], None),
    ("What is the hotel limit for grade G7 in a Tier 2 city?", ["Archive", "Restricted"], None),
    ("What should I do if I lose my laptop?", ["Archive", "Restricted"], None),
    ("What does SOP-SEC-014 cover?", ["Archive", "Restricted"], None),
    ("What is the annual learning budget?", ["Archive", "Restricted"], None),
    ("What are the payment terms with Kaveri Logistics?", ["Archive", "Restricted"], None),
    ("When are supplier deliveries?", ["Archive", "Restricted"], None),
    ("What is the CEO's salary?", ["Archive", "Restricted"], None),
    ("What is our stock option policy?", ["Archive", "Restricted"], None),
]


class _RetrievalPreviewLLM:
    """Offline fallback when no live LLM key is configured."""

    provider_name = "offline-preview"
    model_name = "retrieval-only"

    async def generate(self, system_prompt: str, user_prompt: str) -> str:
        return "[Retrieval-only mode — set GEMINI_API_KEY or OPENAI_API_KEY for synthesized answers]"

    def ocr_pdf(self, raw_bytes: bytes) -> str:
        return ""

    async def aclose(self) -> None:
        pass


def _select_llm(retrieval_only: bool):
    if retrieval_only:
        return _RetrievalPreviewLLM()
    if settings.gemini_api_key and not settings.gemini_api_key.startswith("your_"):
        return GeminiLLMClient(api_key=settings.gemini_api_key, model_name=settings.gemini_model)
    openai_key = os.environ.get("OPENAI_API_KEY", settings.openai_api_key).strip()
    if openai_key and not openai_key.startswith("your_"):
        return OpenAICompatibleLLMClient(
            api_key=openai_key,
            base_url=os.environ.get("OPENAI_BASE_URL", settings.openai_base_url),
            model_name=os.environ.get("OPENAI_MODEL", settings.openai_model),
        )
    return _RetrievalPreviewLLM()


class _MutableSampleConnector(LocalFolderConnector):
    """LocalFolderConnector with stable Drive-like doc_ids to also test in-place rename."""

    def __init__(self, root_dir: Path) -> None:
        super().__init__(root_dir)
        self.rename_map: dict[str, str] = {}

    def list_files(self, folder_id: str | None = None) -> list[DriveFile]:
        files = super().list_files(folder_id)
        mapped: list[DriveFile] = []
        for f in files:
            new_name = self.rename_map.get(f.doc_id, f.file_name)
            mapped.append(
                DriveFile(
                    doc_id=f.doc_id,
                    file_name=new_name,
                    mime_type=f.mime_type,
                    folder=f.folder,
                    modified_time=f.modified_time,
                    md5_checksum=f.md5_checksum,
                    trashed=f.trashed,
                )
            )
        return mapped


async def run_evaluation(retrieval_only: bool = False, include_ocr_demo: bool = False) -> dict:
    if not SAMPLE_UPLOAD_DIR.exists():
        raise FileNotFoundError(f"Sample dataset not found at {SAMPLE_UPLOAD_DIR}")

    embedder = Embedder()
    llm = _select_llm(retrieval_only=retrieval_only)

    ocr_fn = None
    if include_ocr_demo:
        def _demo_ocr(_raw: bytes) -> str:
            return (
                "VENDOR AGREEMENT (scanned copy)\n"
                "Vendor: Kaveri Logistics (fictional)\n"
                "Payment terms: 45 days from invoice date\n"
                "Termination notice: 60 days\n"
                "Late delivery penalty: 2 percent per week"
            )
        ocr_fn = _demo_ocr

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        corpus_dir = tmp / "drive"
        shutil.copytree(SAMPLE_UPLOAD_DIR, corpus_dir)

        connector = _MutableSampleConnector(corpus_dir)
        store = FAISSVectorStore(tmp / "faiss", dimension=embedder.dimension)
        sync_state = SyncStateStore(tmp / "sync.db")

        pipeline = RAGPipeline(
            connector=connector,
            embedder=embedder,
            vector_store=store,
            sync_state=sync_state,
            llm_client=llm,
            ocr_fn=ocr_fn,
            data_dir=tmp / "data",
        )

        # 1. Initial sync
        sync1 = await pipeline.sync()

        # 2. No-op incremental sync
        sync2 = await pipeline.sync()

        # 3. Run all 11 sample queries
        qa_results = []
        for query, exclude_folders, folder in SAMPLE_QUERIES:
            resp = await pipeline.ask(
                query=query,
                top_k=5,
                folder=folder,
                exclude_folders=exclude_folders,
                hybrid=True,
            )
            qa_results.append(
                {
                    "query": query,
                    "exclude_folders": exclude_folders,
                    "answer": resp.answer,
                    "sources": resp.sources,
                    "retrieved_chunks": resp.retrieved_chunks,
                    "cached": resp.cached,
                    "latency_ms": resp.latency_ms,
                    "top_citation": resp.citations[0].file_name if resp.citations else None,
                }
            )

        # 4. Cache hit check on first query
        cached_resp = await pipeline.ask(
            query=SAMPLE_QUERIES[0][0],
            top_k=5,
            exclude_folders=SAMPLE_QUERIES[0][1],
            hybrid=True,
        )

        # 5. Incremental sync changes: EDIT + RENAME + DELETE
        shutil.copy2(
            SAMPLE_SYNC_CHANGES_DIR / "Refund_Policy.pdf",
            corpus_dir / "Policies" / "Refund_Policy.pdf",
        )
        connector.rename_map["local:SOPs/IT_Security_SOP.txt"] = "SOP-SEC-014.txt"
        (corpus_dir / "HR" / "Leave_Policy.docx").unlink()

        sync3 = await pipeline.sync()

        post_sync_queries = []
        for q in (
            "What is our refund policy?",
            "What does SOP-SEC-014 cover?",
            "How many earned leaves does an intern get?",
        ):
            r = await pipeline.ask(query=q, top_k=5, exclude_folders=["Archive", "Restricted"], hybrid=True)
            post_sync_queries.append(
                {
                    "query": q,
                    "answer": r.answer,
                    "sources": r.sources,
                    "cached": r.cached,
                    "latency_ms": r.latency_ms,
                }
            )

        cache_stats = pipeline.query_cache.stats()
        await pipeline.aclose()

        return {
            "llm_provider": llm.provider_name,
            "llm_model": llm.model_name,
            "initial_sync": {
                "backend": sync1.backend,
                "total_discovered": sync1.total_discovered,
                "added": sync1.added,
                "skipped": sync1.skipped,
                "failed": sync1.failed,
                "total_chunks": sync1.total_chunks,
                "duration_ms": sync1.duration_ms,
            },
            "noop_sync": {
                "unchanged": sync2.unchanged,
                "added": sync2.added,
                "updated": sync2.updated,
                "deleted": sync2.deleted,
                "duration_ms": sync2.duration_ms,
            },
            "sample_queries": qa_results,
            "cache_hit_check": {
                "query": SAMPLE_QUERIES[0][0],
                "cached": cached_resp.cached,
                "latency_ms": cached_resp.latency_ms,
            },
            "incremental_sync_changes": {
                "updated": sync3.updated,
                "renamed": sync3.renamed,
                "deleted": sync3.deleted,
                "unchanged": sync3.unchanged,
                "total_chunks": sync3.total_chunks,
                "duration_ms": sync3.duration_ms,
            },
            "post_sync_queries": post_sync_queries,
            "cache_stats": cache_stats,
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Nimbus Drive RAG end-to-end.")
    parser.add_argument("--retrieval-only", action="store_true", help="Skip live LLM generation.")
    parser.add_argument("--ocr-demo", action="store_true", help="Simulate OCR output for scanned PDF.")
    parser.add_argument("--out", type=Path, default=None, help="Optional JSON output path.")
    args = parser.parse_args()

    results = asyncio.run(
        run_evaluation(retrieval_only=args.retrieval_only, include_ocr_demo=args.ocr_demo)
    )
    payload = json.dumps(results, indent=2)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(payload, encoding="utf-8")
        print(f"Wrote evaluation results to {args.out}")
    else:
        print(payload)


if __name__ == "__main__":
    main()
