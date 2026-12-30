from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Request, Response
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from app.config import settings
from app.rag.pipeline import RAGPipeline, SyncJob, SyncReport

router = APIRouter()
STATIC_INDEX = Path(__file__).resolve().parent.parent / "static" / "index.html"


class SyncRequest(BaseModel):
    folder_id: str | None = Field(
        default=None,
        description="Optional Google Drive folder ID override (defaults to GDRIVE_FOLDER_ID).",
    )
    background: bool = Field(
        default=False,
        description="If true, run ingestion asynchronously in the background and return a job_id.",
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
    duration_ms: float
    details: list[dict[str, str]]


class SyncJobResponse(BaseModel):
    job_id: str
    status: str
    created_at: str
    finished_at: str | None = None
    folder_id: str | None = None
    error: str | None = None
    report: SyncResponse | None = None


class DocumentItem(BaseModel):
    doc_id: str
    file_name: str
    folder: str
    modified_time: str
    chunk_count: int
    source: str = "gdrive"


class CitationResponse(BaseModel):
    chunk_id: str
    doc_id: str
    file_name: str
    folder: str
    source: str
    score: float


class AskRequest(BaseModel):
    query: str = Field(..., min_length=1, description="User question to answer.")
    top_k: int | None = Field(default=None, ge=1, le=20)
    folder: str | None = Field(default=None, description="Optional folder metadata filter.")
    exclude_folders: list[str] | None = Field(
        default=None,
        description="Optional list of folders to exclude (e.g. ['Archive', 'Restricted']).",
    )
    file_name: str | None = Field(default=None, description="Optional exact filename filter.")
    source: str | None = Field(default=None, description="Optional source filter (e.g. 'gdrive').")
    hybrid: bool | None = Field(
        default=None,
        description="Override hybrid dense+BM25 retrieval (defaults to HYBRID_SEARCH setting).",
    )


class AskResponse(BaseModel):
    answer: str
    sources: list[str]
    retrieved_chunks: int
    cached: bool
    latency_ms: float
    citations: list[CitationResponse] = Field(default_factory=list)


def get_pipeline(request: Request) -> RAGPipeline:
    pipeline = getattr(request.app.state, "pipeline", None)
    if pipeline is None:
        raise HTTPException(status_code=503, detail="RAG pipeline is not initialized.")
    return pipeline


def _report_to_response(report: SyncReport) -> SyncResponse:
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
        duration_ms=report.duration_ms,
        details=report.details,
    )


def _job_to_response(job: SyncJob) -> SyncJobResponse:
    return SyncJobResponse(
        job_id=job.job_id,
        status=job.status,
        created_at=job.created_at,
        finished_at=job.finished_at,
        folder_id=job.folder_id,
        error=job.error,
        report=_report_to_response(job.report) if job.report else None,
    )


@router.get("/", include_in_schema=False)
async def root() -> FileResponse:
    return FileResponse(STATIC_INDEX)


@router.get("/health")
async def health(pipeline: RAGPipeline = Depends(get_pipeline)) -> dict:
    docs = await pipeline.list_documents()
    return {
        "status": "ok",
        "vector_store": pipeline.vector_store.backend_name,
        "hybrid_search": settings.hybrid_search,
        "indexed_chunks": pipeline.vector_store.count(),
        "synced_documents": len(docs),
        "llm_provider": settings.llm_provider,
        "llm_model": (
            settings.openai_model if settings.llm_provider == "openai" else settings.gemini_model
        ),
        "cache": pipeline.query_cache.stats(),
    }


@router.get("/documents", response_model=list[DocumentItem])
async def list_documents(pipeline: RAGPipeline = Depends(get_pipeline)) -> list[DocumentItem]:
    records = await pipeline.list_documents()
    return [
        DocumentItem(
            doc_id=r.doc_id,
            file_name=r.file_name,
            folder=r.folder,
            modified_time=r.modified_time,
            chunk_count=r.chunk_count,
            source="gdrive",
        )
        for r in records
    ]


@router.post("/sync-drive", response_model=SyncResponse | SyncJobResponse)
async def sync_drive(
    background_tasks: BackgroundTasks,
    payload: SyncRequest | None = None,
    background: bool = False,
    pipeline: RAGPipeline = Depends(get_pipeline),
) -> SyncResponse | Response:
    folder_id = payload.folder_id if payload else None
    run_in_bg = background or (payload.background if payload else False)

    if run_in_bg:
        job = pipeline.create_sync_job(folder_id=folder_id)
        background_tasks.add_task(pipeline.run_sync_job, job)
        return JSONResponse(status_code=202, content=_job_to_response(job).model_dump())

    try:
        report = await pipeline.sync(folder_id=folder_id)
        return _report_to_response(report)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.get("/sync-jobs", response_model=list[SyncJobResponse])
async def list_sync_jobs(pipeline: RAGPipeline = Depends(get_pipeline)) -> list[SyncJobResponse]:
    return [_job_to_response(j) for j in pipeline.list_jobs()]


@router.get("/sync-jobs/{job_id}", response_model=SyncJobResponse)
async def get_sync_job(
    job_id: str,
    pipeline: RAGPipeline = Depends(get_pipeline),
) -> SyncJobResponse:
    job = pipeline.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Sync job '{job_id}' not found.")
    return _job_to_response(job)


@router.post("/ask", response_model=AskResponse)
async def ask(
    payload: AskRequest,
    pipeline: RAGPipeline = Depends(get_pipeline),
) -> AskResponse:
    try:
        result = await pipeline.ask(
            query=payload.query,
            top_k=payload.top_k,
            folder=payload.folder,
            exclude_folders=payload.exclude_folders,
            file_name=payload.file_name,
            source=payload.source,
            hybrid=payload.hybrid,
        )
        return AskResponse(
            answer=result.answer,
            sources=result.sources,
            retrieved_chunks=result.retrieved_chunks,
            cached=result.cached,
            latency_ms=result.latency_ms,
            citations=[
                CitationResponse(
                    chunk_id=c.chunk_id,
                    doc_id=c.doc_id,
                    file_name=c.file_name,
                    folder=c.folder,
                    source=c.source,
                    score=c.score,
                )
                for c in result.citations
            ],
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.delete("/cache")
async def clear_cache(pipeline: RAGPipeline = Depends(get_pipeline)) -> dict:
    pipeline.query_cache.clear()
    return {"cleared": True, "cache": pipeline.query_cache.stats()}
