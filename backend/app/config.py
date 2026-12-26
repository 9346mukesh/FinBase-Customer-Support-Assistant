
from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


BACKEND_DIR = Path(__file__).resolve().parents[1]


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    # Embedding configuration
    embedding_model_name: str
    embedding_model_revision: str
    embedding_batch_size: int = Field(gt=0)
    # Groq LLM configuration
    groq_api_key: SecretStr | None = None
    groq_model: str = "openai/gpt-oss-120b"

    # ChromaDB configuration
    chroma_persist_directory: Path = BACKEND_DIR / "vector_store"
    chroma_collection_name: str = "fintech_knowledge_base"
    vector_store_batch_size: int = Field(default=100, gt=0)
    # CORS configuration
    cors_allowed_origins: list[str] = Field(default_factory=list)

    model_config = SettingsConfigDict(
        env_file=BACKEND_DIR / ".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )


@lru_cache
def get_settings() -> Settings:
    """Return a cached application settings instance."""
    return Settings()
