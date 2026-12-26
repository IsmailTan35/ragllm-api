import os
from dataclasses import dataclass, field


def _list(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


@dataclass(frozen=True)
class Settings:
    database_url: str = os.environ.get(
        "DATABASE_URL", "postgresql://ragllm:ragllm_local@localhost:5432/ragllm"
    )
    ollama_url: str = os.environ.get("OLLAMA_URL", "http://localhost:11434")
    embed_model: str = os.environ.get("EMBED_MODEL", "bge-m3")
    embed_dim: int = int(os.environ.get("EMBED_DIM", "1024"))
    llm_model: str = os.environ.get("LLM_MODEL", "gemma3:4b")
    llm_num_ctx: int = int(os.environ.get("LLM_NUM_CTX", "8192"))
    top_k: int = int(os.environ.get("TOP_K", "6"))
    chunk_size: int = int(os.environ.get("CHUNK_SIZE", "1200"))
    chunk_overlap: int = int(os.environ.get("CHUNK_OVERLAP", "200"))
    upload_dir: str = os.environ.get("UPLOAD_DIR", "./uploads")
    max_upload_mb: int = int(os.environ.get("MAX_UPLOAD_MB", "50"))
    ocr_languages: str = os.environ.get("OCR_LANGUAGES", "tur+eng")
    # Document processing: number of documents processed at once; time (s) and size (MB) limits for URL import.
    ingest_concurrency: int = int(os.environ.get("INGEST_CONCURRENCY", "2"))
    url_fetch_timeout: float = float(os.environ.get("URL_FETCH_TIMEOUT", "20"))
    url_max_mb: int = int(os.environ.get("URL_MAX_MB", "10"))
    # Search: default vector store (pgvector | qdrant), the Qdrant and reranker services.
    vector_store: str = os.environ.get("VECTOR_STORE", "pgvector")
    qdrant_url: str = os.environ.get("QDRANT_URL", "http://localhost:6333")
    qdrant_collection: str = os.environ.get("QDRANT_COLLECTION", "ragllm_chunks")
    qdrant_hnsw_m: int = int(os.environ.get("QDRANT_HNSW_M", "16"))
    qdrant_hnsw_ef_construct: int = int(os.environ.get("QDRANT_HNSW_EF_CONSTRUCT", "100"))
    reranker_url: str = os.environ.get("RERANKER_URL", "http://localhost:8081")
    rerank: bool = os.environ.get("RERANK", "false").strip().lower() in ("1", "true", "yes", "on")
    cors_origins: list[str] = field(
        default_factory=lambda: _list(os.environ.get("CORS_ORIGINS", "http://localhost:3000"))
    )


settings = Settings()
