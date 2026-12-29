from __future__ import annotations

import io
import logging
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
GOOGLE_FOLDER_MIME = "application/vnd.google-apps.folder"
PDF_MIME = "application/pdf"
DOCX_MIME = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
TXT_MIME = "text/plain"

SUPPORTED_MIMES = {
    GOOGLE_DOC_MIME,
    PDF_MIME,
    DOCX_MIME,
    TXT_MIME,
}


@dataclass(frozen=True)
class DriveFile:
    """Metadata and optional content for a file discovered in a source connector."""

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
    """Connects to Google Drive via Service Account or OAuth and fetches documents."""

    def __init__(
        self,
        auth_mode: str | None = None,
        credentials_path: str | None = None,
        token_path: str | None = None,
    ) -> None:
        self.auth_mode = (auth_mode or settings.gdrive_auth_mode).lower()
        self.credentials_path = Path(credentials_path or settings.gdrive_credentials_path)
        self.token_path = Path(token_path or settings.gdrive_token_path)
        self._service = None

    def _get_credentials(self):
        if not self.credentials_path.exists():
            raise FileNotFoundError(
                f"Google Drive credentials file not found at '{self.credentials_path}'. "
                "Place your service_account.json or OAuth client_secret.json there."
            )

        if self.auth_mode == "service_account":
            return service_account.Credentials.from_service_account_file(
                str(self.credentials_path),
                scopes=SCOPES,
            )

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
            return creds

        raise ValueError(f"Unsupported GDRIVE_AUTH_MODE: {self.auth_mode}")

    @property
    def service(self):
        if self._service is None:
            creds = self._get_credentials()
            self._service = build("drive", "v3", credentials=creds, cache_discovery=False)
        return self._service

    def list_files(self, folder_id: str | None = None) -> list[DriveFile]:
        """Recursively list all non-trashed files under the given Google Drive folder."""
        root_id = folder_id or settings.gdrive_folder_id
        if not root_id:
            raise ValueError("GDRIVE_FOLDER_ID must be configured or passed to /sync-drive.")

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
        """Download a regular file or export a Google Doc as plain text."""
        if file_info.mime_type == GOOGLE_DOC_MIME:
            request = self.service.files().export_media(
                fileId=file_info.doc_id,
                mimeType="text/plain",
            )
        else:
            request = self.service.files().get_media(fileId=file_info.doc_id)

        buffer = io.BytesIO()
        downloader = MediaIoBaseDownload(buffer, request)
        done = False
        while not done:
            _, done = downloader.next_chunk()
        return buffer.getvalue()


class LocalFolderConnector:
    """Local directory connector for offline testing against sample_data/."""

    EXT_TO_MIME = {
        ".pdf": PDF_MIME,
        ".docx": DOCX_MIME,
        ".txt": TXT_MIME,
    }

    def __init__(self, root_dir: str | Path) -> None:
        self.root_dir = Path(root_dir)

    def list_files(self, folder_id: str | None = None) -> list[DriveFile]:
        base = Path(folder_id) if folder_id else self.root_dir
        if not base.exists():
            raise FileNotFoundError(f"Local folder not found: {base}")

        results: list[DriveFile] = []
        for path in sorted(base.rglob("*")):
            if not path.is_file():
                continue
            rel = path.relative_to(base)
            folder = str(rel.parent) if str(rel.parent) != "." else "root"
            ext = path.suffix.lower()
            mime_type = self.EXT_TO_MIME.get(ext, "application/octet-stream")
            stat = path.stat()
            results.append(
                DriveFile(
                    doc_id=f"local:{rel.as_posix()}",
                    file_name=path.name,
                    mime_type=mime_type,
                    folder=folder,
                    modified_time=str(stat.st_mtime_ns),
                    md5_checksum=str(stat.st_size),
                )
            )
        return results

    def download_file(self, file_info: DriveFile) -> bytes:
        rel = file_info.doc_id.removeprefix("local:")
        return (self.root_dir / rel).read_bytes()
