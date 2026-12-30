from __future__ import annotations

import logging
import re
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

STOP_WORDS = frozenset(
    {
        "a", "about", "an", "and", "are", "as", "at", "be", "by", "can", "do",
        "does", "for", "from", "get", "have", "how", "i", "if", "in", "is", "it",
        "many", "me", "my", "of", "on", "or", "our", "should", "that", "the",
        "their", "they", "this", "to", "us", "we", "what", "when", "where",
        "which", "who", "with", "you", "your",
    }
)


@dataclass(frozen=True)
class SearchResult:
    """A retrieved chunk with relevance score and document metadata."""

    chunk_id: str
    doc_id: str
    file_name: str
    folder: str
    source: str
    chunk_text: str
    score: float


class VectorStore(Protocol):
    """Unified vector + hybrid store interface for OpenSearch and FAISS."""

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
        file_name: str | None = None,
        source: str | None = None,
        query_text: str | None = None,
        hybrid: bool | None = None,
    ) -> list[SearchResult]: ...

    def count(self) -> int: ...


def _build_fts5_query(query_text: str) -> str:
    """Convert raw user question into a safe SQLite FTS5 OR query over salient terms."""
    tokens = re.findall(r"[A-Za-z0-9]+", query_text.lower())
    salient = [tok for tok in tokens if tok not in STOP_WORDS and (len(tok) >= 2 or tok.isdigit())]
    if not salient:
        salient = [tok for tok in tokens if tok]
    if not salient:
        return ""
    # Deduplicate while preserving order
    unique = list(dict.fromkeys(salient))
    return " OR ".join(f'"{tok}"' for tok in unique)


def _rrf_fuse(
    dense_hits: list[SearchResult],
    lexical_hits: list[SearchResult],
    top_k: int,
    rrf_k: int = 60,
    dense_weight: float = 1.0,
    lexical_weight: float = 1.0,
) -> list[SearchResult]:
    """Combine dense semantic rankings and BM25 lexical rankings via Reciprocal Rank Fusion."""
    scores: dict[str, float] = {}
    items: dict[str, SearchResult] = {}

    for rank, hit in enumerate(dense_hits, start=1):
        scores[hit.chunk_id] = scores.get(hit.chunk_id, 0.0) + dense_weight / (rrf_k + rank)
        items[hit.chunk_id] = hit

    for rank, hit in enumerate(lexical_hits, start=1):
        scores[hit.chunk_id] = scores.get(hit.chunk_id, 0.0) + lexical_weight / (rrf_k + rank)
        items.setdefault(hit.chunk_id, hit)

    ranked_ids = sorted(scores, key=lambda cid: scores[cid], reverse=True)[:top_k]
    return [
        SearchResult(
            chunk_id=items[cid].chunk_id,
            doc_id=items[cid].doc_id,
            file_name=items[cid].file_name,
            folder=items[cid].folder,
            source=items[cid].source,
            chunk_text=items[cid].chunk_text,
            score=round(scores[cid], 6),
        )
        for cid in ranked_ids
    ]


class OpenSearchVectorStore:
    """OpenSearch k-NN + BM25 hybrid vector store with metadata filtering and incremental updates."""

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
                    "file_name": {
                        "type": "keyword",
                        "fields": {"text": {"type": "text"}},
                    },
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

    @staticmethod
    def _build_bool_filter(
        folder: str | None = None,
        exclude_folders: list[str] | None = None,
        file_name: str | None = None,
        source: str | None = None,
    ) -> dict | None:
        filter_clauses: list[dict] = []
        must_not_clauses: list[dict] = []

        if folder:
            filter_clauses.append({"term": {"folder": folder}})
        if file_name:
            filter_clauses.append({"term": {"file_name": file_name}})
        if source:
            filter_clauses.append({"term": {"source": source}})
        if exclude_folders:
            must_not_clauses.append({"terms": {"folder": exclude_folders}})

        if not filter_clauses and not must_not_clauses:
            return None
        return {
            "bool": {
                "filter": filter_clauses,
                "must_not": must_not_clauses,
            }
        }

    @staticmethod
    def _parse_hits(response: dict) -> list[SearchResult]:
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

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 5,
        folder: str | None = None,
        exclude_folders: list[str] | None = None,
        file_name: str | None = None,
        source: str | None = None,
        query_text: str | None = None,
        hybrid: bool | None = None,
    ) -> list[SearchResult]:
        use_hybrid = settings.hybrid_search if hybrid is None else hybrid
        candidate_k = top_k * 3 if (use_hybrid and query_text) else top_k
        bool_filter = self._build_bool_filter(
            folder=folder,
            exclude_folders=exclude_folders,
            file_name=file_name,
            source=source,
        )

        knn_clause: dict = {
            "vector": query_embedding.tolist(),
            "k": candidate_k,
        }
        if bool_filter is not None:
            knn_clause["filter"] = bool_filter

        dense_resp = self.client.search(
            index=self.index_name,
            body={
                "size": candidate_k,
                "query": {"knn": {"embedding": knn_clause}},
            },
        )
        dense_hits = self._parse_hits(dense_resp)

        if not (use_hybrid and query_text and query_text.strip()):
            return dense_hits[:top_k]

        bm25_query: dict = {
            "bool": {
                "must": [
                    {
                        "multi_match": {
                            "query": query_text,
                            "fields": ["chunk_text", "file_name.text^1.5"],
                        }
                    }
                ],
            }
        }
        if bool_filter is not None:
            bm25_query["bool"]["filter"] = bool_filter["bool"]["filter"]
            bm25_query["bool"]["must_not"] = bool_filter["bool"]["must_not"]

        try:
            lexical_resp = self.client.search(
                index=self.index_name,
                body={"size": candidate_k, "query": bm25_query},
            )
            lexical_hits = self._parse_hits(lexical_resp)
        except Exception as exc:
            logger.warning("OpenSearch BM25 search failed; returning dense hits: %s", exc)
            return dense_hits[:top_k]

        return _rrf_fuse(dense_hits, lexical_hits, top_k=top_k, rrf_k=settings.rrf_k)

    def count(self) -> int:
        res = self.client.count(index=self.index_name)
        return int(res.get("count", 0))


class FAISSVectorStore:
    """Local FAISS + SQLite FTS5 hybrid store supporting exact incremental sync & metadata filters."""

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
            conn.execute(
                """
                CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                    chunk_id UNINDEXED,
                    file_name,
                    folder,
                    chunk_text
                )
                """
            )
            # Backfill FTS5 if upgrading an existing chunks.db
            chunks_count = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
            fts_count = conn.execute("SELECT COUNT(*) FROM chunks_fts").fetchone()[0]
            if chunks_count > 0 and fts_count == 0:
                conn.execute(
                    """
                    INSERT INTO chunks_fts (chunk_id, file_name, folder, chunk_text)
                    SELECT chunk_id, file_name, folder, chunk_text FROM chunks
                    """
                )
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
                conn.execute("DELETE FROM chunks_fts WHERE chunk_id = ?", (chunk.chunk_id,))
                conn.execute(
                    """
                    INSERT INTO chunks_fts (chunk_id, file_name, folder, chunk_text)
                    VALUES (?, ?, ?, ?)
                    """,
                    (chunk.chunk_id, chunk.file_name, chunk.folder, chunk.chunk_text),
                )
            conn.commit()
        self.index = self._load_or_rebuild_index()

    def delete_by_doc_id(self, doc_id: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "DELETE FROM chunks_fts WHERE chunk_id IN (SELECT chunk_id FROM chunks WHERE doc_id = ?)",
                (doc_id,),
            )
            conn.execute("DELETE FROM chunks WHERE doc_id = ?", (doc_id,))
            conn.commit()
        self.index = self._load_or_rebuild_index()

    def update_file_name(self, doc_id: str, new_file_name: str, folder: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE chunks SET file_name = ?, folder = ? WHERE doc_id = ?",
                (new_file_name, folder, doc_id),
            )
            conn.execute(
                "DELETE FROM chunks_fts WHERE chunk_id IN (SELECT chunk_id FROM chunks WHERE doc_id = ?)",
                (doc_id,),
            )
            conn.execute(
                """
                INSERT INTO chunks_fts (chunk_id, file_name, folder, chunk_text)
                SELECT chunk_id, file_name, folder, chunk_text FROM chunks WHERE doc_id = ?
                """,
                (doc_id,),
            )
            conn.commit()

    @staticmethod
    def _matches_filters(
        row: sqlite3.Row,
        folder: str | None,
        excluded: set[str],
        file_name: str | None,
        source: str | None,
    ) -> bool:
        if folder and row["folder"] != folder:
            return False
        if row["folder"] in excluded:
            return False
        if file_name and row["file_name"] != file_name:
            return False
        if source and row["source"] != source:
            return False
        return True

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 5,
        folder: str | None = None,
        exclude_folders: list[str] | None = None,
        file_name: str | None = None,
        source: str | None = None,
        query_text: str | None = None,
        hybrid: bool | None = None,
    ) -> list[SearchResult]:
        if self.index.ntotal == 0:
            return []

        use_hybrid = settings.hybrid_search if hybrid is None else hybrid
        excluded = set(exclude_folders or [])
        has_filters = bool(folder or excluded or file_name or source)
        candidate_k = top_k * 3 if (use_hybrid and query_text) else top_k

        # When filters are active, scan enough FAISS neighbors so excluded folders never starve results
        fetch_k = self.index.ntotal if has_filters else min(self.index.ntotal, max(candidate_k * 2, 20))
        q = np.asarray([query_embedding], dtype=np.float32)
        scores, indices = self.index.search(q, fetch_k)

        with self._connect() as conn:
            rows = conn.execute(
                "SELECT chunk_id, doc_id, file_name, folder, source, chunk_text FROM chunks ORDER BY row_id ASC"
            ).fetchall()

            row_by_chunk_id = {row["chunk_id"]: row for row in rows}
            dense_hits: list[SearchResult] = []
            for score, idx in zip(scores[0], indices[0]):
                if idx < 0 or idx >= len(rows):
                    continue
                row = rows[idx]
                if not self._matches_filters(row, folder, excluded, file_name, source):
                    continue
                dense_hits.append(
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
                if len(dense_hits) >= candidate_k:
                    break

            if not (use_hybrid and query_text and query_text.strip()):
                return dense_hits[:top_k]

            fts_query = _build_fts5_query(query_text)
            if not fts_query:
                return dense_hits[:top_k]

            lexical_hits: list[SearchResult] = []
            try:
                fts_rows = conn.execute(
                    """
                    SELECT chunk_id, bm25(chunks_fts, 2.0, 1.0, 1.0) AS bm25_rank
                    FROM chunks_fts
                    WHERE chunks_fts MATCH ?
                    ORDER BY bm25_rank ASC
                    LIMIT ?
                    """,
                    (fts_query, max(candidate_k * 4, 50)),
                ).fetchall()
                for fts_row in fts_rows:
                    row = row_by_chunk_id.get(fts_row["chunk_id"])
                    if row is None:
                        continue
                    if not self._matches_filters(row, folder, excluded, file_name, source):
                        continue
                    lexical_hits.append(
                        SearchResult(
                            chunk_id=row["chunk_id"],
                            doc_id=row["doc_id"],
                            file_name=row["file_name"],
                            folder=row["folder"],
                            source=row["source"],
                            chunk_text=row["chunk_text"],
                            score=float(-fts_row["bm25_rank"]),
                        )
                    )
                    if len(lexical_hits) >= candidate_k:
                        break
            except sqlite3.OperationalError as exc:
                logger.warning("FTS5 BM25 query failed (%s); using dense results only.", exc)
                return dense_hits[:top_k]

        return _rrf_fuse(dense_hits, lexical_hits, top_k=top_k, rrf_k=settings.rrf_k)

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
