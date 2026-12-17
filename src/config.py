"""Central settings, read from environment variables (or a local .env file)."""

from __future__ import annotations

from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # LLM (Pipeline A)
    gemini_api_key: str | None = None
    gemini_model: str = "gemini-2.5-flash"
    # Illustrative prices (USD per 1M tokens) used only for cost estimates; set from the current pricing page.
    gemini_input_price_per_mtok: float = 0.30
    gemini_output_price_per_mtok: float = 2.50

    # Pipeline B (fine-tuned local model)
    local_base_model: str = "Qwen/Qwen2.5-1.5B-Instruct"
    local_adapter_path: str = "checkpoints/clinextract-lora"
    # Rough amortised GPU cost per hour, for cost-per-1k-notes estimates of Pipeline B.
    local_gpu_cost_per_hour: float = 0.60

    # Service
    database_url: str = "sqlite:///./clinextract.db"
    redis_url: str = "redis://localhost:6379/0"
    celery_broker_url: str = "redis://localhost:6379/1"
    celery_result_backend: str = "redis://localhost:6379/2"
    celery_task_always_eager: bool = False
    api_keys: str = "dev-key-change-me"
    rate_limit_per_minute: int = 60
    rate_limit_fail_open: bool = True
    default_extractor: str = "rules"
    max_note_chars: int = Field(default=50_000, ge=100)

    @property
    def api_key_list(self) -> list[str]:
        return [k.strip() for k in self.api_keys.split(",") if k.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
