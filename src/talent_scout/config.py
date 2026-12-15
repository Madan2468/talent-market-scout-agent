"""Application configuration and resilient LLM construction helpers."""

from __future__ import annotations

from functools import lru_cache
from typing import Any, Optional, Type, TypeVar

from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import Runnable
from pydantic import BaseModel
from pydantic_settings import BaseSettings, SettingsConfigDict

T = TypeVar("T", bound=BaseModel)


class Settings(BaseSettings):
    """Typed environment settings loaded from .env and process environment."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Primary LLM configuration
    llm_provider: str = "openai"
    llm_model: str = "gpt-4o-mini"

    # Optional fallback LLM configuration when primary fails or emits malformed output
    llm_fallback_provider: str = ""
    llm_fallback_model: str = ""

    # Provider API keys
    openai_api_key: str = ""
    anthropic_api_key: str = ""
    google_api_key: str = ""

    # Adzuna API credentials (free developer account at developer.adzuna.com)
    adzuna_app_id: str = ""
    adzuna_app_key: str = ""

    # Graph behavior defaults
    min_postings_threshold: int = 15
    batch_size: int = 40
    default_currency: str = "USD"
    store_persist_path: str = ".scout_store.json"
    llm_temperature: float = 0.1
    llm_max_retries: int = 3

    # Security & abuse protection
    session_secret: str = ""
    demo_access_token: str = ""
    max_scans_per_ip_per_hour: int = 12
    max_concurrent_scans: int = 4
    daily_scan_budget: int = 200


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached settings instance."""
    return Settings()


def _create_provider_chat_model(
    provider: str,
    model_name: str,
    settings: Settings,
    temperature: float,
) -> BaseChatModel:
    """Instantiate a LangChain BaseChatModel for the requested provider."""
    norm = provider.strip().lower()
    if norm == "openai":
        from langchain_openai import ChatOpenAI

        kwargs: dict[str, Any] = {
            "model": model_name,
            "temperature": temperature,
            "max_retries": 2,
        }
        if settings.openai_api_key:
            kwargs["api_key"] = settings.openai_api_key
        return ChatOpenAI(**kwargs)

    if norm in ("anthropic", "claude"):
        from langchain_anthropic import ChatAnthropic

        kwargs = {
            "model": model_name,
            "temperature": temperature,
            "max_retries": 2,
        }
        if settings.anthropic_api_key:
            kwargs["api_key"] = settings.anthropic_api_key
        return ChatAnthropic(**kwargs)

    if norm in ("google", "google_genai", "gemini"):
        from langchain_google_genai import ChatGoogleGenerativeAI

        kwargs = {
            "model": model_name,
            "max_retries": 2,
        }
        if not model_name.startswith("gemini-2.5"):
            kwargs["temperature"] = temperature
        if settings.google_api_key:
            kwargs["google_api_key"] = settings.google_api_key
        return ChatGoogleGenerativeAI(**kwargs)

    raise ValueError(
        f"Unsupported LLM_PROVIDER '{provider}'. Expected one of: openai, anthropic, google_genai."
    )


def build_chat_models(settings: Optional[Settings] = None) -> tuple[BaseChatModel, Optional[BaseChatModel]]:
    """Build primary and optional fallback BaseChatModel instances."""
    cfg = settings or get_settings()
    primary = _create_provider_chat_model(
        cfg.llm_provider, cfg.llm_model, cfg, cfg.llm_temperature
    )
    fallback: Optional[BaseChatModel] = None
    if cfg.llm_fallback_provider and cfg.llm_fallback_model:
        fallback = _create_provider_chat_model(
            cfg.llm_fallback_provider,
            cfg.llm_fallback_model,
            cfg,
            cfg.llm_temperature,
        )
    return primary, fallback


def build_structured_runnable(
    primary_llm: BaseChatModel,
    schema: Type[T],
    fallback_llm: Optional[BaseChatModel] = None,
    max_attempts: int = 3,
) -> Runnable[Any, T]:
    """Attach structured output, retry on malformed output/transient errors, and optional model fallback."""
    structured_primary = primary_llm.with_structured_output(schema).with_retry(
        stop_after_attempt=max_attempts,
    )
    if fallback_llm is not None:
        structured_fallback = fallback_llm.with_structured_output(schema).with_retry(
            stop_after_attempt=2,
        )
        return structured_primary.with_fallbacks([structured_fallback])
    return structured_primary
