from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.routes import router
from app.config import settings
from app.connectors.gdrive import DocumentConnector, GoogleDriveConnector, LocalFolderConnector
from app.embedding.embedder import Embedder
from app.rag.pipeline import RAGPipeline
from app.search.store import create_vector_store
from app.search.sync_state import SyncStateStore

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def _create_connector() -> DocumentConnector:
    if settings.data_source.strip().lower() == "local":
        logger.info("Using LocalFolderConnector at %s", settings.local_data_dir)
        return LocalFolderConnector(settings.local_data_dir)
    logger.info("Using GoogleDriveConnector (auth_mode=%s)", settings.gdrive_auth_mode)
    return GoogleDriveConnector()


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings.ensure_dirs()
    embedder = Embedder()
    vector_store = create_vector_store(dimension=embedder.dimension)
    sync_state = SyncStateStore(settings.sync_db_path)
    connector = _create_connector()
    pipeline = RAGPipeline(
        connector=connector,
        embedder=embedder,
        vector_store=vector_store,
        sync_state=sync_state,
    )
    app.state.pipeline = pipeline
    try:
        yield
    finally:
        await pipeline.aclose()


def create_app() -> FastAPI:
    app = FastAPI(
        title="Nimbus Drive RAG API",
        description=(
            "Personal ChatGPT over Google Drive powered by FastAPI, SentenceTransformers, "
            "OpenSearch/FAISS Hybrid Search (k-NN + BM25 RRF), and Gemini/OpenAI."
        ),
        version="0.2.0",
        lifespan=lifespan,
    )
    app.include_router(router)
    return app


app = create_app()
