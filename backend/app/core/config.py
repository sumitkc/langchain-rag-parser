"""Application settings."""

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# backend/store holds the transcripts, audio and the Chroma vector database.
STORE_DIR = Path(__file__).resolve().parents[2] / "store"


@dataclass(frozen=True)
class Settings:
    app_name: str = "langchain-rag-pipeline"
    version: str = "1.0.0"
    openai_api_key: str | None = field(default_factory=lambda: os.getenv("OPENAI_API_KEY"))
    openai_model: str = field(default_factory=lambda: os.getenv("OPENAI_MODEL", "gpt-4o-mini"))
    cors_origins: list[str] = field(
        default_factory=lambda: os.getenv("CORS_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000").split(",")
    )
    cors_origin_regex: str | None = field(default_factory=lambda: os.getenv("CORS_ORIGIN_REGEX") or None)
    # RAG settings
    chroma_dir: str = field(default_factory=lambda: os.getenv("CHROMA_DIR", str(STORE_DIR / "chroma")))
    chroma_collection: str = field(default_factory=lambda: os.getenv("CHROMA_COLLECTION", "podcast_chunks"))
    transcripts_dir: str = field(
        default_factory=lambda: os.getenv("TRANSCRIPTS_DIR", str(STORE_DIR / "transcripts"))
    )
    transcribe_model: str = field(
        default_factory=lambda: os.getenv("TRANSCRIBE_MODEL", "gpt-4o-transcribe-diarize")
    )
    embedding_model: str = field(
        default_factory=lambda: os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
    )
    # "question": one chunk per question + all replies until the next question; "tokens": pack turns to a size
    chunk_strategy: str = field(default_factory=lambda: os.getenv("CHUNK_STRATEGY", "question"))
    chunk_qa_max_tokens: int = field(default_factory=lambda: int(os.getenv("CHUNK_QA_MAX_TOKENS", "600")))
    chunk_max_tokens: int = field(default_factory=lambda: int(os.getenv("CHUNK_MAX_TOKENS", "150")))
    chunk_overlap_turns: int = field(default_factory=lambda: int(os.getenv("CHUNK_OVERLAP_TURNS", "1")))
    top_k: int = field(default_factory=lambda: int(os.getenv("TOP_K", "24")))
    max_chunks_per_episode: int = field(
        default_factory=lambda: int(os.getenv("MAX_CHUNKS_PER_EPISODE", "4"))
    )


settings = Settings()
