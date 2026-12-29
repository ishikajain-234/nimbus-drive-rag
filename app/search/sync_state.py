from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class SyncedFileRecord:
    """Persisted sync metadata for an indexed Drive document."""

    doc_id: str
    file_name: str
    folder: str
    modified_time: str
    md5_checksum: str
    chunk_count: int


class SyncStateStore:
    """SQLite-backed state store for incremental Google Drive sync."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS synced_files (
                    doc_id TEXT PRIMARY KEY,
                    file_name TEXT NOT NULL,
                    folder TEXT NOT NULL,
                    modified_time TEXT NOT NULL,
                    md5_checksum TEXT NOT NULL DEFAULT '',
                    chunk_count INTEGER NOT NULL DEFAULT 0,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            conn.commit()

    def get_all(self) -> dict[str, SyncedFileRecord]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT doc_id, file_name, folder, modified_time, md5_checksum, chunk_count FROM synced_files"
            ).fetchall()
        return {
            row["doc_id"]: SyncedFileRecord(
                doc_id=row["doc_id"],
                file_name=row["file_name"],
                folder=row["folder"],
                modified_time=row["modified_time"],
                md5_checksum=row["md5_checksum"],
                chunk_count=row["chunk_count"],
            )
            for row in rows
        }

    def upsert(self, record: SyncedFileRecord) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO synced_files (doc_id, file_name, folder, modified_time, md5_checksum, chunk_count, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
                ON CONFLICT(doc_id) DO UPDATE SET
                    file_name = excluded.file_name,
                    folder = excluded.folder,
                    modified_time = excluded.modified_time,
                    md5_checksum = excluded.md5_checksum,
                    chunk_count = excluded.chunk_count,
                    updated_at = CURRENT_TIMESTAMP
                """,
                (
                    record.doc_id,
                    record.file_name,
                    record.folder,
                    record.modified_time,
                    record.md5_checksum,
                    record.chunk_count,
                ),
            )
            conn.commit()

    def update_file_name(self, doc_id: str, new_file_name: str, folder: str) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE synced_files
                SET file_name = ?, folder = ?, updated_at = CURRENT_TIMESTAMP
                WHERE doc_id = ?
                """,
                (new_file_name, folder, doc_id),
            )
            conn.commit()

    def delete(self, doc_id: str) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM synced_files WHERE doc_id = ?", (doc_id,))
            conn.commit()
