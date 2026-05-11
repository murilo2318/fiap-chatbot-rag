from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Configurações centralizadas carregadas via variáveis de ambiente / .env.

    Todas as credenciais e parâmetros sensíveis residem aqui, nunca hardcoded
    no código-fonte. A validação automática do Pydantic garante que valores
    ausentes ou com tipo errado causem falha rápida na inicialização da API.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ── LLM (OpenAI) ──────────────────────────────────────────────────────────
    openai_api_key: str
    llm_chat_model: str = "gpt-4o-mini"
    llm_embedding_model: str = "text-embedding-3-small"
    llm_temperature: float = 0.7

    # ── Banco vetorial (Qdrant) ───────────────────────────────────────────────
    qdrant_endpoint: str
    qdrant_api_key: str | None = None

    # ── RAG ───────────────────────────────────────────────────────────────────
    chunk_size: int = 800
    chunk_overlap: int = 150
    rag_top_k: int = 4
    history_limit: int = 10

    # ── API ───────────────────────────────────────────────────────────────────
    allowed_origins: str = "*"
    log_level: str = "INFO"


@lru_cache
def get_settings() -> Settings:
    """Retorna instância singleton de Settings (lru_cache garante uma só leitura)."""
    return Settings()
