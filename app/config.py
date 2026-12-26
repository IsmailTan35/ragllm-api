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
    cors_origins: list[str] = field(
        default_factory=lambda: _list(os.environ.get("CORS_ORIGINS", "http://localhost:3000"))
    )


settings = Settings()
