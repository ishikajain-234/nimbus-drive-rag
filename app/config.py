from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application configuration loaded from environment variables or .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # LLM Provider ("gemini" or "openai")
    llm_provider: str = "gemini"

    # Gemini LLM
    gemini_api_key: str = ""
    gemini_model: str = "gemini-4-hydrogen"

    # Optional OpenAI-compatible LLM
    openai_api_key: str = ""
    openai_base_url: str = "https://api.openai.com/v1"
    openai_model: str = "gpt-4o-mini"

    # Data Source ("gdrive" or "local")
    data_source: str = "gdrive"
    local_data_dir: str = "sample_data/nimbus_sample_data/drive_upload"

    # Google Drive
    gdrive_auth_mode: str = "service_account"  # "service_account" or "oauth"
    gdrive_credentials_path: str = "credentials/service_account.json"
    gdrive_token_path: str = "credentials/token.json"
    gdrive_folder_id: str = ""

    # Embeddings
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_batch_size: int = 32

    # Vector Store & Hybrid Search
    vector_store_backend: str = "auto"  # "auto", "opensearch", or "faiss"
    opensearch_url: str = "http://localhost:9200"
    opensearch_index: str = "nimbus_chunks"
    faiss_index_dir: str = "data/faiss_index"
    hybrid_search: bool = True
    rrf_k: int = 60

    # Document Processing & Retrieval
    enable_ocr: bool = True
    chunk_size: int = 700
    chunk_overlap: int = 120
    top_k: int = 5

    # Async Pipeline & Caching
    sync_concurrency: int = 4
    cache_max_size: int = 256
    cache_ttl_seconds: int = 300

    # Storage & Sync State
    data_dir: str = "data"
    sync_db_path: str = "data/sync_state.db"

    def ensure_dirs(self) -> None:
        """Create required local data directories if they do not exist."""
        Path(self.data_dir).mkdir(parents=True, exist_ok=True)
        Path(self.data_dir, "raw_docs").mkdir(parents=True, exist_ok=True)
        Path(self.faiss_index_dir).mkdir(parents=True, exist_ok=True)
        Path(self.sync_db_path).parent.mkdir(parents=True, exist_ok=True)


settings = Settings()
