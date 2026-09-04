from enum import Enum
from functools import lru_cache
from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class AppEnv(str, Enum):
    dev = "dev"
    staging = "staging"
    prod = "prod"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,   # APP_ENV, app_env, App_Env all match
        extra="ignore",
    )

    # --- structural config: safe to default here ---
    app_env: AppEnv = AppEnv.dev
    log_level: str = "INFO"
    log_dir: str = "./logs"
    log_backup_days: int = 7

    #LOCAL MODELS
    use_ollama: bool = True
    ollama_model: str = "qwen3.5:4b"
    ollama_embedding_model:str = "qwen3-embedding:8b"

    #LLM AND EMBEDDING API'S
    gemini_llm_model:str = "gemini-3.6-flash"
    gemini_embedding_model:str = "gemini-embedding-2"

    #Caching
    max_retries: int = 3
    cache_ttl_seconds: int = 300
    rate_limit: str = 60

    #Vector Store and Chunking Configs
    chroma_persist_dir:str = './chroma'
    chroma_collection_name:str = "prod_rag_doc_store_v1"
    chunk_size:int = 600
    chunk_overlap:int=120
    retrieval_tok_k:int=5
    ingestion_batch_size:int = 50
    embeddings_filter_threshold:float = 0.25
    chroma_hnsw_space:str = "cosine"
    s3_bucket_name:str | None = "prod-rag-api-documents"
    embedding_dimensions:int = 3072

    #Corrective RAG (if this is true we will go through the llm grader and if not then the rrf fusoon grader approach to check for query rewrite or not)
    use_llm_grader:bool = True
    max_retry_re_query:int = 2

    # --- secrets: NO default, must come from env ---
    gemini_api_key: SecretStr | None = None

    @field_validator("gemini_api_key")
    @classmethod
    def require_key_in_prod(cls, v, info):
        if info.data.get("app_env") == AppEnv.prod and not v:
            raise ValueError("GEMINI_API_KEY is required in prod")
        return v


@lru_cache
def get_settings() -> Settings:
    return Settings()
