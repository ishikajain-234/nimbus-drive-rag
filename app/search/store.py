from __future__ import annotations

import logging
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import faiss
import numpy as np
from opensearchpy import OpenSearch, helpers

from app.config import settings
from app.processing.chunker import DocumentChunk

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SearchResult:
    """A retrieved chunk with similarity score and document metadata."""

    chunk_id: str
    doc_id: str
    file_name: str
    folder: str
    source: str
    chunk_text: str
    score: float


class VectorStore(Protocol):
    """Unified vector store interface for OpenSearch and FAISS."""

    backend_name: str

    def upsert_chunks(self, chunks: list[DocumentChunk], embeddings: np.ndarray) -> None: ...

    def delete_by_doc_id(self, doc_id: str) -> None: ...

    def update_file_name(self, doc_id: str, new_file_name: str, folder: str) -> None: ...

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 5,
        folder: str | None = None,
        exclude_folders: list[str] | None = None,
    ) -> list[SearchResult]: ...

    def count(self) -> int: ...


class OpenSearchVectorStore:
    """OpenSearch k-NN vector store with metadata filtering and incremental updates."""

    backend_name = "opensearch"

    def __init__(self, url: str, index_name: str, dimension: int) -> None:
        self.url = url
        self.index_name = index_name
        self.dimension = dimension
        self.client = OpenSearch(hosts=[url], timeout=10)
        self._ensure_index()

    def _ensure_index(self) -> None:
        if self.client.indices.exists(index=self.index_name):
            return
        body = {
            "settings": {
                "index": {
                    "knn": True,
                }
            },
            "mappings": {
                "properties": {
                    "chunk_id": {"type": "keyword"},
                    "doc_id": {"type": "keyword"},
                    "file_name": {"type": "keyword"},
                    "folder": {"type": "keyword"},
                    "source": {"type": "keyword"},
                    "modified_time": {"type": "keyword"},
                    "chunk_index": {"type": "integer"},
                    "chunk_text": {"type": "text"},
                    "embedding": {
                        "type": "knn_vector",
                        "dimension": self.dimension,
                        "method": {
                            "name": "hnsw",
                            "space_type": "cosinesimil",
                            "engine": "lucene",
                        },
                    },
                }
            },
        }
        self.client.indices.create(index=self.index_name, body=body)

    def upsert_chunks(self, chunks: list[DocumentChunk], embeddings: np.ndarray) -> None:
        if not chunks:
            return
        actions = [
            {
                "_index": self.index_name,
                "_id": chunk.chunk_id,
                "_source": {
                    "chunk_id": chunk.chunk_id,
                    "doc_id": chunk.doc_id,
                    "file_name": chunk.file_name,
                    "folder": chunk.folder,
                    "source": chunk.source,
                    "modified_time": chunk.modified_time,
                    "chunk_index": chunk.chunk_index,
                    "chunk_text": chunk.chunk_text,
                    "embedding": embeddings[i].tolist(),
                },
            }
            for i, chunk in enumerate(chunks)
        ]
        helpers.bulk(self.client, actions, refresh=True)

    def delete_by_doc_id(self, doc_id: str) -> None:
        self.client.delete_by_query(
            index=self.index_name,
            body={"query": {"term": {"doc_id": doc_id}}},
            refresh=True,
        )

    def update_file_name(self, doc_id: str, new_file_name: str, folder: str) -> None:
        self.client.update_by_query(
            index=self.index_name,
            body={
                "script": {
                    "source": "ctx._source.file_name = params.file_name; ctx._source.folder = params.folder;",
                    "lang": "painless",
                    "params": {"file_name": new_file_name, "folder": folder},
                },
                "query": {"term": {"doc_id": doc_id}},
            },
            refresh=True,
        )

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 5,
        folder: str | None = None,
        exclude_folders: list[str] | None = None,
    ) -> list[SearchResult]:
        knn_clause: dict = {
            "vector": query_embedding.tolist(),
            "k": top_k,
        }
        filter_clauses: list[dict] = []
        must_not_clauses: list[dict] = []

        if folder:
            filter_clauses.append({"term": {"folder": folder}})
        if exclude_folders:
            must_not_clauses.append({"terms": {"folder": exclude_folders}})

        if filter_clauses or must_not_clauses:
            knn_clause["filter"] = {
                "bool": {
                    "filter": filter_clauses,
                    "must_not": must_not_clauses,
                }
            }

        response = self.client.search(
            index=self.index_name,
            body={
                "size": top_k,
                "query": {"knn": {"embedding": knn_clause}},
            },
        )
        hits = response.get("hits", {}).get("hits", [])
        return [
            SearchResult(
                chunk_id=hit["_source"]["chunk_id"],
                doc_id=hit["_source"]["doc_id"],
                file_name=hit["_source"]["file_name"],
                folder=hit["_source"]["folder"],
                source=hit["_source"]["source"],
                chunk_text=hit["_source"]["chunk_text"],
                score=float(hit.get("_score", 0.0)),
            )
            for hit in hits
        ]

    def count(self) -> int:
        res = self.client.count(index=self.index_name)
        return int(res.get("count", 0))


class FAISSVectorStore:
    """Local FAISS vector store backed by SQLite metadata for exact incremental sync."""

    backend_name = "faiss"

    def __init__(self, index_dir: str | Path, dimension: int) -> None:
        self.index_dir = Path(index_dir)
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.dimension = dimension
        self.index_path = self.index_dir / "index.faiss"
        self.db_path = self.index_dir / "chunks.db"
        self._init_db()
        self.index = self._load_or_rebuild_index()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS chunks (
                    row_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    chunk_id TEXT UNIQUE NOT NULL,
                    doc_id TEXT NOT NULL,
                    file_name TEXT NOT NULL,
                    folder TEXT NOT NULL,
                    source TEXT NOT NULL,
                    modified_time TEXT NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    chunk_text TEXT NOT NULL,
                    embedding BLOB NOT NULL
                )
                """
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_chunks_doc_id ON chunks(doc_id)")
            conn.commit()

    def _load_or_rebuild_index(self) -> faiss.IndexFlatIP:
        index = faiss.IndexFlatIP(self.dimension)
        with self._connect() as conn:
            rows = conn.execute("SELECT embedding FROM chunks ORDER BY row_id ASC").fetchall()
        if rows:
            matrix = np.vstack(
                [np.frombuffer(r["embedding"], dtype=np.float32) for r in rows]
            ).astype(np.float32)
            index.add(matrix)
        faiss.write_index(index, str(self.index_path))
        return index

    def upsert_chunks(self, chunks: list[DocumentChunk], embeddings: np.ndarray) -> None:
        if not chunks:
            return
        with self._connect() as conn:
            for i, chunk in enumerate(chunks):
                vec_bytes = np.asarray(embeddings[i], dtype=np.float32).tobytes()
                conn.execute(
                    """
                    INSERT INTO chunks (chunk_id, doc_id, file_name, folder, source, modified_time, chunk_index, chunk_text, embedding)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(chunk_id) DO UPDATE SET
                        doc_id = excluded.doc_id,
                        file_name = excluded.file_name,
                        folder = excluded.folder,
                        source = excluded.source,
                        modified_time = excluded.modified_time,
                        chunk_index = excluded.chunk_index,
                        chunk_text = excluded.chunk_text,
                        embedding = excluded.embedding
                    """,
                    (
                        chunk.chunk_id,
                        chunk.doc_id,
                        chunk.file_name,
                        chunk.folder,
                        chunk.source,
                        chunk.modified_time,
                        chunk.chunk_index,
                        chunk.chunk_text,
                        vec_bytes,
                    ),
                )
            conn.commit()
        self.index = self._load_or_rebuild_index()

    def delete_by_doc_id(self, doc_id: str) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM chunks WHERE doc_id = ?", (doc_id,))
            conn.commit()
        self.index = self._load_or_rebuild_index()

    def update_file_name(self, doc_id: str, new_file_name: str, folder: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE chunks SET file_name = ?, folder = ? WHERE doc_id = ?",
                (new_file_name, folder, doc_id),
            )
            conn.commit()

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 5,
        folder: str | None = None,
        exclude_folders: list[str] | None = None,
    ) -> list[SearchResult]:
        if self.index.ntotal == 0:
            return []

        # Fetch extra candidates when metadata filters are active
        fetch_k = min(self.index.ntotal, top_k * 5 if (folder or exclude_folders) else top_k)
        q = np.asarray([query_embedding], dtype=np.float32)
        scores, indices = self.index.search(q, fetch_k)

        with self._connect() as conn:
            rows = conn.execute(
                "SELECT chunk_id, doc_id, file_name, folder, source, chunk_text FROM chunks ORDER BY row_id ASC"
            ).fetchall()

        results: list[SearchResult] = []
        excluded = set(exclude_folders or [])
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(rows):
                continue
            row = rows[idx]
            if folder and row["folder"] != folder:
                continue
            if row["folder"] in excluded:
                continue
            results.append(
                SearchResult(
                    chunk_id=row["chunk_id"],
                    doc_id=row["doc_id"],
                    file_name=row["file_name"],
                    folder=row["folder"],
                    source=row["source"],
                    chunk_text=row["chunk_text"],
                    score=float(score),
                )
            )
            if len(results) >= top_k:
                break
        return results

    def count(self) -> int:
        return int(self.index.ntotal)


def create_vector_store(dimension: int) -> VectorStore:
    """Create the configured vector store (OpenSearch with automatic FAISS fallback)."""
    backend = settings.vector_store_backend.lower()

    if backend == "faiss":
        logger.info("Using FAISS vector store at %s", settings.faiss_index_dir)
        return FAISSVectorStore(settings.faiss_index_dir, dimension=dimension)

    if backend in ("opensearch", "auto"):
        try:
            client = OpenSearch(hosts=[settings.opensearch_url], timeout=2)
            if client.ping():
                logger.info("Connected to OpenSearch at %s", settings.opensearch_url)
                return OpenSearchVectorStore(
                    url=settings.opensearch_url,
                    index_name=settings.opensearch_index,
                    dimension=dimension,
                )
        except Exception as exc:
            if backend == "opensearch":
                raise RuntimeError(
                    f"OpenSearch requested but unreachable at {settings.opensearch_url}: {exc}"
                ) from exc
            logger.warning("OpenSearch unreachable (%s); falling back to FAISS.", exc)

    logger.info("Using FAISS fallback vector store at %s", settings.faiss_index_dir)
    return FAISSVectorStore(settings.faiss_index_dir, dimension=dimension)
