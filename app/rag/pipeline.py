from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

from google import genai

from app.config import settings
from app.connectors.gdrive import DocumentConnector, DriveFile
from app.embedding.embedder import Embedder
from app.processing.chunker import build_chunks
from app.processing.parser import parse_document
from app.search.store import SearchResult, VectorStore
from app.search.sync_state import SyncStateStore, SyncedFileRecord

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = (
    "You are Nimbus AI, an enterprise knowledge assistant. "
    "Answer the user's question using ONLY the provided document excerpts. "
    "Be concise, accurate, and cite specific facts or numbers from the context. "
    "If the provided excerpts do not contain enough information to answer the question, "
    "say clearly that the documents do not cover this topic—never invent or guess information."
)


@dataclass
class SyncReport:
    """Summary returned by POST /sync-drive."""

    backend: str
    total_discovered: int = 0
    added: int = 0
    updated: int = 0
    renamed: int = 0
    deleted: int = 0
    unchanged: int = 0
    skipped: int = 0
    failed: int = 0
    total_chunks: int = 0
    details: list[dict[str, str]] = field(default_factory=list)


@dataclass
class AskResponseData:
    """Answer and source citations returned by POST /ask."""

    answer: str
    sources: list[str]
    retrieved_chunks: int = 0
    cached: bool = False


class RAGPipeline:
    """Coordinates incremental Drive sync, vector retrieval, caching, and Gemini QA."""

    def __init__(
        self,
        connector: DocumentConnector,
        embedder: Embedder,
        vector_store: VectorStore,
        sync_state: SyncStateStore,
        llm_client: genai.Client | None = None,
    ) -> None:
        self.connector = connector
        self.embedder = embedder
        self.vector_store = vector_store
        self.sync_state = sync_state
        self._llm_client = llm_client
        self._query_cache: dict[tuple, AskResponseData] = {}

    @property
    def llm_client(self) -> genai.Client:
        if self._llm_client is None:
            if settings.gemini_api_key:
                self._llm_client = genai.Client(api_key=settings.gemini_api_key)
            else:
                self._llm_client = genai.Client()
        return self._llm_client

    def _save_raw_doc(self, file_info: DriveFile, raw_bytes: bytes) -> None:
        raw_dir = Path(settings.data_dir) / "raw_docs"
        raw_dir.mkdir(parents=True, exist_ok=True)
        safe_id = file_info.doc_id.replace("/", "_").replace(":", "_")
        (raw_dir / f"{safe_id}__{file_info.file_name}").write_bytes(raw_bytes)

    def sync(self, folder_id: str | None = None) -> SyncReport:
        """Incrementally sync documents from the configured connector."""
        report = SyncReport(backend=self.vector_store.backend_name)
        drive_files = self.connector.list_files(folder_id=folder_id)
        report.total_discovered = len(drive_files)

        existing = self.sync_state.get_all()
        seen_ids: set[str] = set()

        for file_info in drive_files:
            seen_ids.add(file_info.doc_id)
            prev = existing.get(file_info.doc_id)

            if prev is not None:
                same_content = (
                    prev.modified_time == file_info.modified_time
                    and prev.md5_checksum == file_info.md5_checksum
                )
                if same_content:
                    if prev.file_name != file_info.file_name or prev.folder != file_info.folder:
                        self.vector_store.update_file_name(
                            file_info.doc_id, file_info.file_name, file_info.folder
                        )
                        self.sync_state.update_file_name(
                            file_info.doc_id, file_info.file_name, file_info.folder
                        )
                        report.renamed += 1
                        report.details.append(
                            {
                                "file": file_info.file_name,
                                "action": "renamed",
                                "reason": f"Renamed from {prev.file_name}",
                            }
                        )
                    else:
                        report.unchanged += 1
                    continue

            # New or updated file: download and parse
            try:
                raw_bytes = self.connector.download_file(file_info)
            except Exception as exc:
                logger.exception("Failed to download %s", file_info.file_name)
                report.failed += 1
                report.details.append(
                    {"file": file_info.file_name, "action": "failed", "reason": str(exc)}
                )
                continue

            self._save_raw_doc(file_info, raw_bytes)
            parsed = parse_document(raw_bytes, file_info.mime_type, file_info.file_name)

            if parsed.status == "skipped":
                if prev is not None:
                    self.vector_store.delete_by_doc_id(file_info.doc_id)
                    self.sync_state.delete(file_info.doc_id)
                report.skipped += 1
                report.details.append(
                    {"file": file_info.file_name, "action": "skipped", "reason": parsed.reason}
                )
                continue

            if parsed.status == "failed":
                report.failed += 1
                report.details.append(
                    {"file": file_info.file_name, "action": "failed", "reason": parsed.reason}
                )
                continue

            chunks = build_chunks(
                text=parsed.text,
                doc_id=file_info.doc_id,
                file_name=file_info.file_name,
                folder=file_info.folder,
                modified_time=file_info.modified_time,
                source="gdrive",
            )
            if not chunks:
                report.skipped += 1
                report.details.append(
                    {"file": file_info.file_name, "action": "skipped", "reason": "No chunks generated"}
                )
                continue

            embeddings = self.embedder.embed_texts([c.chunk_text for c in chunks])
            if prev is not None:
                self.vector_store.delete_by_doc_id(file_info.doc_id)
                report.updated += 1
                action = "updated"
            else:
                report.added += 1
                action = "added"

            self.vector_store.upsert_chunks(chunks, embeddings)
            self.sync_state.upsert(
                SyncedFileRecord(
                    doc_id=file_info.doc_id,
                    file_name=file_info.file_name,
                    folder=file_info.folder,
                    modified_time=file_info.modified_time,
                    md5_checksum=file_info.md5_checksum,
                    chunk_count=len(chunks),
                )
            )
            report.details.append(
                {
                    "file": file_info.file_name,
                    "action": action,
                    "reason": f"Indexed {len(chunks)} chunks",
                }
            )

        # Remove documents deleted or trashed from Drive
        for old_id, old_record in existing.items():
            if old_id not in seen_ids:
                self.vector_store.delete_by_doc_id(old_id)
                self.sync_state.delete(old_id)
                report.deleted += 1
                report.details.append(
                    {
                        "file": old_record.file_name,
                        "action": "deleted",
                        "reason": "Removed from source folder",
                    }
                )

        report.total_chunks = self.vector_store.count()
        self._query_cache.clear()
        return report

    def ask(
        self,
        query: str,
        top_k: int | None = None,
        folder: str | None = None,
        exclude_folders: list[str] | None = None,
    ) -> AskResponseData:
        """Retrieve relevant chunks and generate a grounded answer via Gemini."""
        k = top_k or settings.top_k
        cache_key = (
            query.strip().lower(),
            k,
            folder,
            tuple(sorted(exclude_folders)) if exclude_folders else None,
        )
        if cache_key in self._query_cache:
            cached_resp = self._query_cache[cache_key]
            return AskResponseData(
                answer=cached_resp.answer,
                sources=cached_resp.sources,
                retrieved_chunks=cached_resp.retrieved_chunks,
                cached=True,
            )

        query_vec = self.embedder.embed_query(query)
        results: list[SearchResult] = self.vector_store.search(
            query_embedding=query_vec,
            top_k=k,
            folder=folder,
            exclude_folders=exclude_folders,
        )

        if not results:
            return AskResponseData(
                answer="I could not find any relevant information in the synced documents.",
                sources=[],
                retrieved_chunks=0,
                cached=False,
            )

        context_blocks = []
        unique_sources: list[str] = []
        for idx, hit in enumerate(results, start=1):
            context_blocks.append(
                f"[{idx}] Source: {hit.file_name} (folder: {hit.folder})\n{hit.chunk_text}"
            )
            if hit.file_name not in unique_sources:
                unique_sources.append(hit.file_name)

        prompt = (
            "Context excerpts from synced company documents:\n\n"
            + "\n\n---\n\n".join(context_blocks)
            + f"\n\nQuestion: {query}\n\nAnswer:"
        )

        interaction = self.llm_client.interactions.create(
            model=settings.gemini_model,
            system_instruction=SYSTEM_PROMPT,
            input=prompt,
            store=False,
        )
        answer = (interaction.output_text or "").strip()
        if not answer:
            answer = "I could not generate an answer from the retrieved context."

        response = AskResponseData(
            answer=answer,
            sources=unique_sources,
            retrieved_chunks=len(results),
            cached=False,
        )
        self._query_cache[cache_key] = response
        return response
