from functools import lru_cache
from typing import Union

from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_ollama import OllamaEmbeddings

from app.config import AppEnv, get_settings

settings = get_settings()


@lru_cache
def get_embeddings() -> Union[OllamaEmbeddings, GoogleGenerativeAIEmbeddings]:
    # Pinned to the same dimension on both backends: qwen3-embedding:8b
    # natively outputs 4096, gemini-embedding-2 defaults to 3072. Without
    # forcing both to match, switching USE_OLLAMA against the same Chroma
    # collection would break search on dimension mismatch.
    if settings.use_ollama and settings.app_env == AppEnv.dev:
        return OllamaEmbeddings(
            model=settings.ollama_embedding_model,
            dimensions=settings.embedding_dimensions,
        )
    return GoogleGenerativeAIEmbeddings(
        model=settings.gemini_embedding_model,
        google_api_key=settings.gemini_api_key.get_secret_value() if settings.gemini_api_key else None,
        output_dimensionality=settings.embedding_dimensions,
    )


@lru_cache
def get_vectorstore() -> Chroma:
    return Chroma(
        collection_name=settings.chroma_collection_name,
        embedding_function=get_embeddings(),
        persist_directory=settings.chroma_persist_dir,
        collection_metadata={"hnsw:space": settings.chroma_hnsw_space},
    )
