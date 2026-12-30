from __future__ import annotations

import hashlib
import io
import logging
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from google.auth.transport.requests import Request
from google.oauth2 import service_account
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build
from googleapiclient.http import MediaIoBaseDownload

from app.config import settings

logger = logging.getLogger(__name__)

SCOPES = ["https://www.googleapis.com/auth/drive.readonly"]

GOOGLE_DOC_MIME = "application/vnd.google-apps.document"
GOOGLE_SHEET_MIME = "application/vnd.google-apps.spreadsheet"
GOOGLE_SLIDES_MIME = "application/vnd.google-apps.presentation"
GOOGLE_FOLDER_MIME = "application/vnd.google-apps.folder"
PDF_MIME = "application/pdf"
DOCX_MIME = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
TXT_MIME = "text/plain"
MD_MIME = "text/markdown"
CSV_MIME = "text/csv"

GOOGLE_EXPORT_MIMES = {
    GOOGLE_DOC_MIME: TXT_MIME,
    GOOGLE_SHEET_MIME: CSV_MIME,
    GOOGLE_SLIDES_MIME: TXT_MIME,
}

SUPPORTED_MIMES = {
    GOOGLE_DOC_MIME,
    GOOGLE_SHEET_MIME,
    GOOGLE_SLIDES_MIME,
    PDF_MIME,
    DOCX_MIME,
    TXT_MIME,
    MD_MIME,
    CSV_MIME,
}


@dataclass(frozen=True)
class DriveFile:
    """Metadata for a file discovered in a document source connector."""

    doc_id: str
    file_name: str
    mime_type: str
    folder: str
    modified_time: str
    md5_checksum: str = ""
    trashed: bool = False


class DocumentConnector(Protocol):
    """Protocol for document source connectors (Google Drive, local folder, etc.)."""

    def list_files(self, folder_id: str | None = None) -> list[DriveFile]: ...

    def download_file(self, file_info: DriveFile) -> bytes: ...


class GoogleDriveConnector:
    """Thread-safe Google Drive v3 connector supporting Service Account and OAuth."""

    def __init__(
        self,
        auth_mode: str | None = None,
        credentials_path: str | None = None,
        token_path: str | None = None,
    ) -> None:
        self.auth_mode = (auth_mode or settings.gdrive_auth_mode).lower()
        self.credentials_path = Path(credentials_path or settings.gdrive_credentials_path)
        self.token_path = Path(token_path or settings.gdrive_token_path)
        self._creds = None
        self._creds_lock = threading.Lock()
        self._thread_local = threading.local()

    def _get_credentials(self):
        with self._creds_lock:
            if self._creds is not None:
                if self.auth_mode == "oauth" and self._creds.expired and self._creds.refresh_token:
                    self._creds.refresh(Request())
                    self.token_path.parent.mkdir(parents=True, exist_ok=True)
                    self.token_path.write_text(self._creds.to_json(), encoding="utf-8")
                return self._creds

            if not self.credentials_path.exists():
                raise FileNotFoundError(
                    f"Google Drive credentials file not found at '{self.credentials_path}'. "
                    "Place your service_account.json or OAuth client_secret.json there."
                )

            if self.auth_mode == "service_account":
                self._creds = service_account.Credentials.from_service_account_file(
                    str(self.credentials_path),
                    scopes=SCOPES,
                )
                return self._creds

            if self.auth_mode == "oauth":
                creds = None
                if self.token_path.exists():
                    creds = Credentials.from_authorized_user_file(str(self.token_path), SCOPES)
                if not creds or not creds.valid:
                    if creds and creds.expired and creds.refresh_token:
                        creds.refresh(Request())
                    else:
                        flow = InstalledAppFlow.from_client_secrets_file(
                            str(self.credentials_path),
                            SCOPES,
                        )
                        creds = flow.run_local_server(port=0)
                    self.token_path.parent.mkdir(parents=True, exist_ok=True)
                    self.token_path.write_text(creds.to_json(), encoding="utf-8")
                self._creds = creds
                return self._creds

            raise ValueError(f"Unsupported GDRIVE_AUTH_MODE: {self.auth_mode}")

    @property
    def service(self):
        """Return a thread-local Drive API v3 client (safe for concurrent async downloads)."""
        svc = getattr(self._thread_local, "service", None)
        if svc is None:
            creds = self._get_credentials()
            svc = build("drive", "v3", credentials=creds, cache_discovery=False)
            self._thread_local.service = svc
        return svc

    def list_files(self, folder_id: str | None = None) -> list[DriveFile]:
        """Recursively list all non-trashed files under the given Google Drive folder."""
        root_id = (folder_id or settings.gdrive_folder_id or "").strip()
        if not root_id or root_id.startswith("your_"):
            raise ValueError(
                "GDRIVE_FOLDER_ID is not configured. Set a real Google Drive folder ID "
                "in .env or pass folder_id in the /sync-drive request body."
            )

        results: list[DriveFile] = []
        self._walk_folder(folder_id=root_id, folder_path="", results=results)
        return results

    def _walk_folder(self, folder_id: str, folder_path: str, results: list[DriveFile]) -> None:
        page_token = None
        query = f"'{folder_id}' in parents and trashed = false"

        while True:
            response = (
                self.service.files()
                .list(
                    q=query,
                    spaces="drive",
                    supportsAllDrives=True,
                    includeItemsFromAllDrives=True,
                    fields=(
                        "nextPageToken, "
                        "files(id, name, mimeType, modifiedTime, md5Checksum, trashed)"
                    ),
                    pageToken=page_token,
                    pageSize=100,
                )
                .execute()
            )

            for item in response.get("files", []):
                mime_type = item.get("mimeType", "")
                name = item.get("name", "")
                if mime_type == GOOGLE_FOLDER_MIME:
                    sub_path = f"{folder_path}/{name}" if folder_path else name
                    self._walk_folder(item["id"], sub_path, results)
                else:
                    results.append(
                        DriveFile(
                            doc_id=item["id"],
                            file_name=name,
                            mime_type=mime_type,
                            folder=folder_path or "root",
                            modified_time=item.get("modifiedTime", ""),
                            md5_checksum=item.get("md5Checksum", ""),
                            trashed=bool(item.get("trashed", False)),
                        )
                    )

            page_token = response.get("nextPageToken")
            if not page_token:
                break

    def download_file(self, file_info: DriveFile) -> bytes:
        """Download a binary/text file or export a Google Workspace document."""
        export_mime = GOOGLE_EXPORT_MIMES.get(file_info.mime_type)
        if export_mime:
            request = self.service.files().export_media(
                fileId=file_info.doc_id,
                mimeType=export_mime,
            )
        else:
            request = self.service.files().get_media(
                fileId=file_info.doc_id,
                supportsAllDrives=True,
            )

        buffer = io.BytesIO()
        downloader = MediaIoBaseDownload(buffer, request)
        done = False
        while not done:
            _, done = downloader.next_chunk()
        return buffer.getvalue()


class LocalFolderConnector:
    """Local directory connector for offline testing and demos against sample_data/."""

    EXT_TO_MIME = {
        ".pdf": PDF_MIME,
        ".docx": DOCX_MIME,
        ".txt": TXT_MIME,
        ".md": MD_MIME,
        ".csv": CSV_MIME,
    }

    def __init__(self, root_dir: str | Path) -> None:
        self.root_dir = Path(root_dir)

    def list_files(self, folder_id: str | None = None) -> list[DriveFile]:
        base = Path(folder_id) if folder_id else self.root_dir
        if not base.exists():
            raise FileNotFoundError(f"Local folder not found: {base}")

        results: list[DriveFile] = []
        for path in sorted(base.rglob("*")):
            if not path.is_file() or path.name.startswith("."):
                continue
            rel = path.relative_to(base)
            folder = str(rel.parent) if str(rel.parent) != "." else "root"
            ext = path.suffix.lower()
            mime_type = self.EXT_TO_MIME.get(ext, "application/octet-stream")
            stat = path.stat()
            content_hash = hashlib.md5(path.read_bytes()).hexdigest()
            results.append(
                DriveFile(
                    doc_id=f"local:{rel.as_posix()}",
                    file_name=path.name,
                    mime_type=mime_type,
                    folder=folder,
                    modified_time=str(stat.st_mtime_ns),
                    md5_checksum=content_hash,
                )
            )
        return results

    def download_file(self, file_info: DriveFile) -> bytes:
        rel = file_info.doc_id.removeprefix("local:")
        return (self.root_dir / rel).read_bytes()
