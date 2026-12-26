from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    data_dir: Path = Path("data")
    index_dir: Path = Path("artifacts")
    model_cache_dir: Path = Path(".cache-models")
    embedding_model: str = "intfloat/multilingual-e5-small"
    embedding_device: Literal["cpu"] = "cpu"
    embedding_query_prefix: str = "query: "
    embedding_passage_prefix: str = "passage: "
    reranker_model: str = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
    reranker_device: Literal["cpu"] = "cpu"
    cpu_threads: int = Field(default=4, ge=1, le=32)
    model_max_tokens: int = Field(default=512, ge=32)
    chunk_max_tokens: int = Field(default=320, ge=16)
    chunk_overlap_tokens: int = Field(default=24, ge=0)
    question_max_tokens: int = Field(default=128, ge=8)
    rrf_constant: int = Field(default=60, ge=1)
    retrieval_top_n: int = Field(default=10, ge=1)
    rerank_top_k: int = Field(default=3, ge=1)
    rerank_threshold: float = Field(default=-1.0, allow_inf_nan=False)
    llm_base_url: str = "https://oai.endpoints.kepler.ai.cloud.ovh.net/v1"
    llm_api_key: SecretStr = SecretStr("")
    llm_model: str = "Qwen3.5-397B-A17B"
    llm_max_tokens: int = Field(default=1024, ge=1, le=1024)
    llm_temperature: float = Field(default=0.1, ge=0, le=2)
    llm_timeout: float = Field(default=60, gt=0, le=300)
    llm_context_tokens: int = Field(default=262144, ge=2048)
    llm_response_format: Literal["json_schema", "json_object"] = "json_schema"

    llm_reasoning_effort: Literal["none", "minimal", "low", "medium", "high", ""] = "none"

    @model_validator(mode="after")
    def validate_limits(self):
        if self.chunk_overlap_tokens >= self.chunk_max_tokens:
            raise ValueError("CHUNK_OVERLAP_TOKENS doit être inférieur à CHUNK_MAX_TOKENS.")
        if self.chunk_max_tokens + self.question_max_tokens + 4 > self.model_max_tokens:
            raise ValueError("Les budgets chunk et question dépassent MODEL_MAX_TOKENS.")
        if not self.llm_base_url.startswith("https://"):
            raise ValueError("LLM_BASE_URL doit utiliser HTTPS.")
        return self

    def index_configuration(self) -> dict:
        names = (
            "embedding_model", "embedding_query_prefix", "embedding_passage_prefix",
            "reranker_model", "model_max_tokens", "chunk_max_tokens",
            "chunk_overlap_tokens", "question_max_tokens",
        )
        return {name: getattr(self, name) for name in names}
