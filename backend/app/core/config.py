"""Application configuration using Pydantic BaseSettings.

Loads settings from environment variables and optionally from a config.yaml file.
"""

from pathlib import Path
from typing import Any

import yaml
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


def _load_yaml_config() -> dict[str, Any]:
    """Load configuration from config.yaml if it exists.

    Returns:
        Dictionary of configuration values from YAML, or empty dict.
    """
    config_paths = [
        Path(__file__).resolve().parent.parent.parent.parent / "config.yaml",
        Path(__file__).resolve().parent.parent.parent / "config.yaml",
    ]
    for config_path in config_paths:
        if config_path.exists():
            with open(config_path) as f:
                return yaml.safe_load(f) or {}
    return {}


class Settings(BaseSettings):
    """Application settings loaded from environment variables and .env file.

    Attributes:
        app_name: Display name of the application.
        debug: Enable debug mode.
        database_url: PostgreSQL connection string.
        redis_url: Redis connection string.
        qdrant_url: Qdrant vector database URL.
        jwt_secret: Secret key for JWT token signing.
        jwt_algorithm: Algorithm used for JWT tokens.
        jwt_expire_minutes: JWT token expiration time in minutes.
        anthropic_api_key: Anthropic API key for Claude.
        openai_api_key: OpenAI API key for embeddings.
        google_client_id: Google OAuth 2.0 client ID.
        google_client_secret: Google OAuth 2.0 client secret.
        confluence_url: Confluence instance URL.
        confluence_api_token: Confluence API token.
        confluence_username: Confluence username for authentication.
        jira_url: Jira instance URL.
        jira_api_token: Jira API token.
        jira_username: Jira username for authentication.
        slack_bot_token: Slack bot OAuth token.
        github_token: GitHub personal access token.
        rag_top_k: Number of documents to retrieve per search.
        rag_chunk_size: Size of text chunks for ingestion.
        rag_chunk_overlap: Overlap between text chunks.
        llm_model: LLM model identifier.
        llm_max_tokens: Maximum tokens for LLM response.
        llm_temperature: LLM temperature setting.
        embedding_model: Embedding model identifier.
    """

    model_config = SettingsConfigDict(
        env_file="../.env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Application
    app_name: str = "Knowledge Bot"
    debug: bool = False

    # Database
    database_url: str = (
        "postgresql+asyncpg://knowledge_bot:password@localhost:5432/knowledge_bot"
    )

    # Redis
    redis_url: str = "redis://localhost:6379/0"

    # Vector DB
    qdrant_url: str = "http://localhost:6333"

    # Auth
    jwt_secret: str = "change-me-to-random-string"
    jwt_algorithm: str = "HS256"
    jwt_expire_minutes: int = 60 * 24  # 24 hours

    google_client_id: str = ""
    google_client_secret: str = ""
    allowed_email_domain: str = ""  # e.g., "blissoo.com" to restrict login

    # LLM & Embedding API Keys
    anthropic_api_key: str = ""
    openai_api_key: str = ""

    # Confluence
    confluence_url: str = ""
    confluence_api_token: str = ""
    confluence_username: str = ""

    # Jira
    jira_url: str = ""
    jira_api_token: str = ""
    jira_username: str = ""

    # Slack
    slack_bot_token: str = ""

    # GitHub
    github_token: str = ""

    # RAG settings (can be overridden by config.yaml)
    rag_top_k: int = Field(default=15)
    rag_chunk_size: int = Field(default=1000)
    rag_chunk_overlap: int = Field(default=200)

    # LLM settings
    llm_provider: str = "anthropic"  # "anthropic" or "openai"
    llm_model: str = ""  # Auto-detected based on provider if empty
    llm_max_tokens: int = 4096
    llm_temperature: float = 0.0

    # Embedding settings
    embedding_model: str = "text-embedding-3-small"


def get_settings() -> Settings:
    """Create a Settings instance, merging YAML config with environment variables.

    Environment variables take precedence over YAML values.

    Returns:
        Configured Settings instance.
    """
    yaml_config = _load_yaml_config()

    # Map YAML nested keys to flat settings keys
    yaml_overrides: dict[str, Any] = {}
    if rag := yaml_config.get("rag"):
        if "top_k" in rag:
            yaml_overrides["rag_top_k"] = rag["top_k"]
        if "chunk_size" in rag:
            yaml_overrides["rag_chunk_size"] = rag["chunk_size"]
        if "chunk_overlap" in rag:
            yaml_overrides["rag_chunk_overlap"] = rag["chunk_overlap"]
    if llm := yaml_config.get("llm"):
        if "provider" in llm:
            yaml_overrides["llm_provider"] = llm["provider"]
        if "model" in llm:
            yaml_overrides["llm_model"] = llm["model"]
        if "max_tokens" in llm:
            yaml_overrides["llm_max_tokens"] = llm["max_tokens"]
        if "temperature" in llm:
            yaml_overrides["llm_temperature"] = llm["temperature"]
    if embedding := yaml_config.get("embedding"):
        if "model" in embedding:
            yaml_overrides["embedding_model"] = embedding["model"]

    # Settings() loads env vars and .env; we only apply YAML defaults
    # for fields not already set by env vars
    return Settings(**yaml_overrides)


settings = get_settings()
