from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from app.rag.pipeline import RAGPipeline

router = APIRouter()
STATIC_INDEX = Path(__file__).resolve().parent.parent / "static" / "index.html"


class SyncRequest(BaseModel):
    folder_id: str | None = Field(
        default=None,
        description="Optional Google Drive folder ID override (defaults to GDRIVE_FOLDER_ID).",
    )


class SyncResponse(BaseModel):
    backend: str
    total_discovered: int
    added: int
    updated: int
    renamed: int
    deleted: int
    unchanged: int
    skipped: int
    failed: int
    total_chunks: int
    details: list[dict[str, str]]


class AskRequest(BaseModel):
    query: str = Field(..., min_length=1, description="User question to answer.")
    top_k: int | None = Field(default=None, ge=1, le=20)
    folder: str | None = Field(default=None, description="Optional folder metadata filter.")
    exclude_folders: list[str] | None = Field(
        default=None,
        description="Optional list of folders to exclude (e.g. ['Archive', 'Restricted']).",
    )


class AskResponse(BaseModel):
    answer: str
    sources: list[str]
    retrieved_chunks: int
    cached: bool


def get_pipeline(request: Request) -> RAGPipeline:
    pipeline = getattr(request.app.state, "pipeline", None)
    if pipeline is None:
        raise HTTPException(status_code=503, detail="RAG pipeline is not initialized.")
    return pipeline


@router.get("/", include_in_schema=False)
def root() -> FileResponse:
    return FileResponse(STATIC_INDEX)


@router.get("/health")
def health(pipeline: RAGPipeline = Depends(get_pipeline)) -> dict:
    return {
        "status": "ok",
        "vector_store": pipeline.vector_store.backend_name,
        "indexed_chunks": pipeline.vector_store.count(),
    }


@router.post("/sync-drive", response_model=SyncResponse)
def sync_drive(
    payload: SyncRequest | None = None,
    pipeline: RAGPipeline = Depends(get_pipeline),
) -> SyncResponse:
    try:
        folder_id = payload.folder_id if payload else None
        report = pipeline.sync(folder_id=folder_id)
        return SyncResponse(
            backend=report.backend,
            total_discovered=report.total_discovered,
            added=report.added,
            updated=report.updated,
            renamed=report.renamed,
            deleted=report.deleted,
            unchanged=report.unchanged,
            skipped=report.skipped,
            failed=report.failed,
            total_chunks=report.total_chunks,
            details=report.details,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.post("/ask", response_model=AskResponse)
def ask(
    payload: AskRequest,
    pipeline: RAGPipeline = Depends(get_pipeline),
) -> AskResponse:
    try:
        result = pipeline.ask(
            query=payload.query,
            top_k=payload.top_k,
            folder=payload.folder,
            exclude_folders=payload.exclude_folders,
        )
        return AskResponse(
            answer=result.answer,
            sources=result.sources,
            retrieved_chunks=result.retrieved_chunks,
            cached=result.cached,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
