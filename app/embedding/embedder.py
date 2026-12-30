from __future__ import annotations

import logging

import numpy as np
from sentence_transformers import SentenceTransformer

from app.config import settings

logger = logging.getLogger(__name__)

BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class Embedder:
    """Batch text embedder backed by SentenceTransformers with offline-cache fast path."""

    def __init__(
        self,
        model_name: str | None = None,
        batch_size: int | None = None,
    ) -> None:
        self.model_name = model_name or settings.embedding_model
        self.batch_size = batch_size or settings.embedding_batch_size
        self._model: SentenceTransformer | None = None

    @property
    def model(self) -> SentenceTransformer:
        if self._model is None:
            try:
                # Fast path: load directly from local HuggingFace cache without network retries
                self._model = SentenceTransformer(self.model_name, local_files_only=True)
            except Exception:
                logger.info("Downloading embedding model %s from HuggingFace Hub...", self.model_name)
                self._model = SentenceTransformer(self.model_name)
        return self._model

    @property
    def dimension(self) -> int:
        get_dim = getattr(
            self.model,
            "get_embedding_dimension",
            self.model.get_sentence_embedding_dimension,
        )
        dim = get_dim()
        if dim is None:
            raise RuntimeError(f"Could not determine embedding dimension for {self.model_name}")
        return int(dim)

    def _is_bge_model(self) -> bool:
        name = self.model_name.lower()
        return "bge-" in name and "v1.5" in name

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        """Encode a list of texts into L2-normalized float32 embeddings in batches."""
        if not texts:
            return np.empty((0, self.dimension), dtype=np.float32)

        vectors = self.model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        """Encode a single query string into a 1D normalized float32 embedding."""
        formatted = f"{BGE_QUERY_PREFIX}{query}" if self._is_bge_model() else query
        vec = self.embed_texts([formatted])
        return vec[0]
