from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.routes import router
from app.config import settings
from app.connectors.gdrive import GoogleDriveConnector
from app.embedding.embedder import Embedder
from app.rag.pipeline import RAGPipeline
from app.search.store import create_vector_store
from app.search.sync_state import SyncStateStore

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings.ensure_dirs()
    embedder = Embedder()
    vector_store = create_vector_store(dimension=embedder.dimension)
    sync_state = SyncStateStore(settings.sync_db_path)
    connector = GoogleDriveConnector()
    app.state.pipeline = RAGPipeline(
        connector=connector,
        embedder=embedder,
        vector_store=vector_store,
        sync_state=sync_state,
    )
    yield


def create_app() -> FastAPI:
    app = FastAPI(
        title="Nimbus Drive RAG API",
        description="Personal ChatGPT over Google Drive powered by FastAPI, SentenceTransformers, OpenSearch/FAISS, and Gemini.",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.include_router(router)
    return app


app = create_app()
