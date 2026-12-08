from functools import lru_cache

from fastapi import HTTPException
from openai import OpenAI

from app.core.config import settings
from app.rag import chroma_store


@lru_cache
def get_openai_client() -> OpenAI:
    if not settings.openai_api_key:
        raise HTTPException(status_code=503, detail="OPENAI_API_KEY is not configured")
    return OpenAI(api_key=settings.openai_api_key)


@lru_cache
def get_chroma_store():
    """Shared LangChain Chroma store."""
    if not settings.openai_api_key:
        raise HTTPException(status_code=503, detail="OPENAI_API_KEY is not configured")
    return chroma_store.get_vectorstore()
