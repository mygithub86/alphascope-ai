"""Configuration management for AlphaScope AI."""

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv
from pydantic import Field
from pydantic_settings import BaseSettings

# Load .env file from project root (override=True to ensure .env takes precedence)
_project_root = Path(__file__).parent.parent.parent
_env_file = _project_root / ".env"
if _env_file.exists():
    load_dotenv(_env_file, override=True)


class EmbeddingsConfig(BaseSettings):
    """Embedding model configuration."""

    model: str = "text-embedding-3-large"
    dimensions: int = 3072
    batch_size: int = 100


class ChunkingConfig(BaseSettings):
    """Document chunking configuration."""

    chunk_size: int = 512
    chunk_overlap: int = 50
    preserve_tables: bool = True
    min_chunk_size: int = 100


class PineconeConfig(BaseSettings):
    """Pinecone vector store configuration."""

    index_name: str = "alphascope-research"
    metric: str = "cosine"
    cloud: str = "aws"
    region: str = "us-east-1"


class SearchConfig(BaseSettings):
    """Hybrid search configuration."""

    top_k: int = 10
    dense_weight: float = 0.7
    sparse_weight: float = 0.3
    rrf_k: int = 60
    rerank_top_n: int = 20


class TrustConfig(BaseSettings):
    """Trust layer (LLM-as-a-Judge) configuration."""

    faithfulness_threshold: float = 0.80
    grounding_model: str = "gpt-4o"
    max_retries: int = 2


class CitationsConfig(BaseSettings):
    """Citation engine configuration."""

    format: str = "[Source: {filename}, Page {page}]"
    link_granularity: str = "sentence"


class LLMConfig(BaseSettings):
    """LLM configuration."""

    generation_model: str = "gpt-4o"
    judge_model: str = "gpt-4o"
    temperature: float = 0.1
    max_tokens: int = 2048


class APIConfig(BaseSettings):
    """API server configuration."""

    host: str = "0.0.0.0"
    port: int = 8000
    cors_origins: list[str] = Field(
        default_factory=lambda: ["http://localhost:8501", "http://localhost:3000"]
    )


class Settings(BaseSettings):
    """Main application settings."""

    # API Keys (from environment variables)
    openai_api_key: str = Field(default="", alias="OPENAI_API_KEY")
    pinecone_api_key: str = Field(default="", alias="PINECONE_API_KEY")
    anthropic_api_key: str = Field(default="", alias="ANTHROPIC_API_KEY")

    # App settings
    app_name: str = "AlphaScope AI"
    app_version: str = "0.1.0"
    debug: bool = False

    # Sub-configurations
    embeddings: EmbeddingsConfig = Field(default_factory=EmbeddingsConfig)
    chunking: ChunkingConfig = Field(default_factory=ChunkingConfig)
    pinecone: PineconeConfig = Field(default_factory=PineconeConfig)
    search: SearchConfig = Field(default_factory=SearchConfig)
    trust: TrustConfig = Field(default_factory=TrustConfig)
    citations: CitationsConfig = Field(default_factory=CitationsConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    api: APIConfig = Field(default_factory=APIConfig)

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        extra = "ignore"

    @classmethod
    def from_yaml(cls, yaml_path: Path | str) -> "Settings":
        """Load settings from a YAML file."""
        yaml_path = Path(yaml_path)
        if not yaml_path.exists():
            return cls()

        with open(yaml_path, "r") as f:
            yaml_config = yaml.safe_load(f)

        if yaml_config is None:
            return cls()

        return cls._parse_yaml_config(yaml_config)

    @classmethod
    def _parse_yaml_config(cls, config: dict[str, Any]) -> "Settings":
        """Parse YAML configuration into Settings object."""
        settings_dict: dict[str, Any] = {}

        # Map app settings
        if "app" in config:
            settings_dict["app_name"] = config["app"].get("name", "AlphaScope AI")
            settings_dict["app_version"] = config["app"].get("version", "0.1.0")
            settings_dict["debug"] = config["app"].get("debug", False)

        # Map sub-configurations
        if "embeddings" in config:
            settings_dict["embeddings"] = EmbeddingsConfig(**config["embeddings"])
        if "chunking" in config:
            settings_dict["chunking"] = ChunkingConfig(**config["chunking"])
        if "pinecone" in config:
            settings_dict["pinecone"] = PineconeConfig(**config["pinecone"])
        if "search" in config:
            settings_dict["search"] = SearchConfig(**config["search"])
        if "trust" in config:
            settings_dict["trust"] = TrustConfig(**config["trust"])
        if "citations" in config:
            settings_dict["citations"] = CitationsConfig(**config["citations"])
        if "llm" in config:
            settings_dict["llm"] = LLMConfig(**config["llm"])
        if "api" in config:
            settings_dict["api"] = APIConfig(**config["api"])

        return cls(**settings_dict)


@lru_cache
def get_settings() -> Settings:
    """Get cached application settings."""
    config_path = Path(__file__).parent.parent.parent / "config" / "settings.yaml"
    return Settings.from_yaml(config_path)
