"""Central configuration loaded from environment variables."""

from __future__ import annotations

from datetime import date, timedelta
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent
# Load .env into os.environ as well so LangSmith/LangChain tracing hooks activate automatically
load_dotenv(PROJECT_ROOT / ".env", override=False)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # LLM (Groq)
    groq_api_key: str = Field(default="")
    groq_model: str = Field(default="openai/gpt-oss-120b")
    llm_temperature: float = Field(default=0.0)
    llm_timeout_seconds: int = Field(default=20)

    # LangSmith
    langsmith_tracing: bool = Field(default=False)
    langsmith_endpoint: str = Field(default="https://api.smith.langchain.com")
    langsmith_api_key: str = Field(default="")
    langsmith_project: str = Field(default="shramii-voice-ai-agent")

    # Databases
    postgres_url: str = Field(
        default="postgresql://shramii:shramii_pass@localhost:5433/shramii_voice"
    )
    mongo_url: str = Field(
        default="mongodb://shramii:shramii_pass@localhost:27017/?authSource=admin"
    )
    mongo_db_name: str = Field(default="shramii_voice")

    # RAG
    embedding_model: str = Field(
        default="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    )
    rag_min_score: float = Field(default=0.35)
    rag_top_k: int = Field(default=3)

    # Policy
    schedule_date: str = Field(default="")
    max_call_attempts: int = Field(default=2)
    max_invalid_key_attempts: int = Field(default=2)
    max_clarification_attempts: int = Field(default=2)
    auto_fill_open_slots: bool = Field(default=False)

    @property
    def target_date(self) -> date:
        if self.schedule_date.strip():
            return date.fromisoformat(self.schedule_date.strip())
        return date.today() + timedelta(days=1)

    @property
    def has_groq_key(self) -> bool:
        key = self.groq_api_key.strip()
        return bool(key) and not key.startswith("your_")

    @property
    def data_dir(self) -> Path:
        return PROJECT_ROOT / "data"

    @property
    def seed_path(self) -> Path:
        return self.data_dir / "seed_data.json"

    @property
    def schema_sql_path(self) -> Path:
        return PROJECT_ROOT / "app" / "db" / "schema.sql"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
