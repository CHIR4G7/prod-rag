from functools import lru_cache
from typing import Union

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_ollama import ChatOllama

from app.config import AppEnv, get_settings

settings = get_settings()


@lru_cache
def get_chat_model() -> Union[ChatOllama, ChatGoogleGenerativeAI]:
    if settings.use_ollama and settings.app_env == AppEnv.dev:
        return ChatOllama(model=settings.ollama_model)
    return ChatGoogleGenerativeAI(
        model=settings.gemini_llm_model,
        google_api_key=settings.gemini_api_key.get_secret_value() if settings.gemini_api_key else None,
    )
