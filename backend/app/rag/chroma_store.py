"""LangChain + Chroma vector store: ingest transcript chunks and retrieve them.

Each chunk becomes a LangChain ``Document`` embedded with ``OpenAIEmbeddings`` and stored in a
persistent Chroma collection. Retrieval is hybrid (vector + BM25, fused with RRF) and returns ``Hit`` objects, so ``answer.py`` is unchanged.
"""

import hashlib
import re
import zlib
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_openai import OpenAIEmbeddings
from rank_bm25 import BM25Plus

from app.core.config import settings
from app.rag.chunking import (
    Chunk,
    TranscriptFormatError,
    Turn,
    chunk_by_question,
    chunk_turns,
    parse_transcript,
)

SUPPORTED = {".txt", ".md"}
ChunkCallback = Callable[[Path, list[Document]], None]


@dataclass
class Hit:
    chunk_id: int
    episode_id: int
    episode_title: str
    start_ts: str
    end_ts: str
    text: str
    score: float = 0.0


def title_from_filename(path: Path) -> str:
    stem = path.stem
    parts = stem.split("_", 1)
    if len(parts) == 2 and parts[0].isdigit():  # drop numeric prefix like "03_"
        stem = parts[1]
    return stem.replace("_", " ").replace("-", " ").strip().title()


def get_embeddings() -> OpenAIEmbeddings:
    return OpenAIEmbeddings(model=settings.embedding_model, api_key=settings.openai_api_key)


def get_vectorstore(
    embeddings: Embeddings | None = None,
    persist_directory: str | None = None,
    collection_name: str | None = None,
    client=None,
) -> Chroma:
    """Open (or create) the Chroma collection. Pass ``client`` to use an in-memory Chroma client."""
    kwargs = {"client": client} if client is not None else {
        "persist_directory": persist_directory or settings.chroma_dir
    }
    return Chroma(
        collection_name=collection_name or settings.chroma_collection,
        embedding_function=embeddings or get_embeddings(),
        collection_metadata={"hnsw:space": "cosine"},
        **kwargs,
    )


def _episode_id(source_path: str) -> int:
    return zlib.crc32(source_path.encode("utf-8"))


def _content_hash(raw: str) -> str:
    """Hash of the file plus the chunking settings, so changing either triggers a re-ingest."""
    if settings.chunk_strategy == "question":
        salt = f"|chunk=question,{settings.chunk_qa_max_tokens}"
    else:
        salt = f"|chunk=tokens,{settings.chunk_max_tokens},{settings.chunk_overlap_turns}"
    return hashlib.sha256((raw + salt).encode("utf-8")).hexdigest()


def split_turns(turns: list[Turn]) -> list[Chunk]:
    """Chunk the speaker turns using the configured strategy."""
    if settings.chunk_strategy == "question":
        return chunk_by_question(turns, settings.chunk_qa_max_tokens)
    return chunk_turns(turns, settings.chunk_max_tokens, settings.chunk_overlap_turns)


def build_documents(path: Path) -> tuple[str, list[Document]]:
    """Parse a transcript and split it into chunk Documents (no embedding, no DB access).

    Returns (content_hash, documents)."""
    raw = path.read_text(encoding="utf-8")
    digest = _content_hash(raw)
    key = str(path.resolve())
    try:
        title, turns = parse_transcript(raw)
    except TranscriptFormatError as exc:
        raise TranscriptFormatError(f"{path.name}: {exc}") from exc

    docs = [
        Document(
            page_content=c.text,
            metadata={
                "source_path": key,
                "content_hash": digest,
                "episode_id": _episode_id(key),
                "episode_title": title or title_from_filename(path),
                "chunk_index": i,
                "start_ts": c.start_ts,
                "end_ts": c.end_ts,
            },
        )
        for i, c in enumerate(split_turns(turns))
    ]
    return digest, docs


def ingest_file(store: Chroma, path: Path, on_chunks: ChunkCallback | None = None) -> str:
    """Ingest one transcript. Returns 'added', 'updated' or 'skipped' (unchanged content hash).

    ``on_chunks(path, docs)`` is called with the chunks just before they are embedded and stored."""
    digest = _content_hash(path.read_text(encoding="utf-8"))
    key = str(path.resolve())

    existing = store.get(where={"source_path": key}, include=["metadatas"])
    if existing["ids"] and all(m.get("content_hash") == digest for m in existing["metadatas"]):
        return "skipped"

    _, docs = build_documents(path)
    if on_chunks:
        on_chunks(path, docs)
    ids = [f"{digest[:16]}-{_episode_id(key)}-{i}" for i in range(len(docs))]
    store.add_documents(docs, ids=ids)  # embeds first, so a failure leaves old chunks intact
    if existing["ids"]:
        store.delete(ids=existing["ids"])
    return "updated" if existing["ids"] else "added"


def transcript_files(directory: Path) -> list[Path]:
    return sorted(p for p in directory.iterdir() if p.suffix.lower() in SUPPORTED)


def ingest_dir(store: Chroma, directory: Path, on_chunks: ChunkCallback | None = None) -> dict[str, int]:
    stats = {"added": 0, "updated": 0, "skipped": 0, "failed": 0}
    files = transcript_files(directory)
    if not files:
        print(f"No .txt/.md transcripts found in {directory}")
    for path in files:
        try:
            result = ingest_file(store, path, on_chunks)
        except (TranscriptFormatError, OSError) as exc:
            print(f"  FAILED  {exc}")
            stats["failed"] += 1
            continue
        stats[result] += 1
        print(f"  {result:<8}{path.name}")
    return stats


RRF_K = 60
STOPWORDS = {
    "a", "an", "the", "and", "or", "of", "to", "in", "on", "for", "with", "is", "are", "was",
    "were", "be", "what", "which", "who", "how", "did", "do", "does", "all", "any", "me", "give",
    "show", "tell", "about", "related", "discussed", "episodes", "episode", "podcast", "podcasts",
    "across", "from", "that", "this", "it", "i", "we", "you", "summary", "summarize",
}


def _tokens(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOPWORDS]


def _key(meta: dict) -> tuple[str, int]:
    return meta["source_path"], meta["chunk_index"]


def _bm25_index(store: Chroma):
    """BM25 index over every stored chunk. Cached on the store, rebuilt when the chunk count changes
    (e.g. after an ingest run in another process)."""
    count = store._collection.count()
    cached = getattr(store, "_bm25_cache", None)
    if cached and cached[0] == count:
        return cached[1], cached[2]
    data = store.get(include=["documents", "metadatas"])
    docs = [
        Document(page_content=text, metadata=meta)
        for text, meta in zip(data["documents"], data["metadatas"])
    ]
    bm25 = BM25Plus([_tokens(d.page_content) for d in docs]) if docs else None
    store._bm25_cache = (count, bm25, docs)
    return bm25, docs


def _keyword_search(store: Chroma, question: str, k: int) -> list[Document]:
    bm25, docs = _bm25_index(store)
    query = _tokens(question)
    if bm25 is None or not query:
        return []
    scores = bm25.get_scores(query)
    terms = set(query)
    # BM25Plus gives every document a baseline score, so keep only chunks that contain a query term
    matching = [i for i, d in enumerate(docs) if terms & set(_tokens(d.page_content))]
    ranked = sorted(matching, key=lambda i: scores[i], reverse=True)[:k]
    return [docs[i] for i in ranked]


def reciprocal_rank_fusion(rankings: list[list[Document]], k: int = RRF_K) -> list[tuple[Document, float]]:
    scores: dict[tuple[str, int], float] = {}
    docs: dict[tuple[str, int], Document] = {}
    for ranking in rankings:
        for rank, doc in enumerate(ranking):
            key = _key(doc.metadata)
            docs[key] = doc
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank + 1)
    return [(docs[key], score) for key, score in sorted(scores.items(), key=lambda kv: kv[1], reverse=True)]


def search(
    store: Chroma,
    question: str,
    top_k: int | None = None,
    per_episode: int | None = None,
    candidates: int = 40,
) -> list[Hit]:
    """Hybrid retrieval: Chroma vector search + BM25 keyword search, merged with Reciprocal Rank
    Fusion. At most ``per_episode`` chunks come from any one episode."""
    top_k = top_k or settings.top_k
    per_episode = per_episode or settings.max_chunks_per_episode

    vector_docs = [d for d, _ in store.similarity_search_with_score(question, k=candidates)]
    keyword_docs = _keyword_search(store, question, candidates)

    hits: list[Hit] = []
    taken: dict[int, int] = {}
    for doc, score in reciprocal_rank_fusion([vector_docs, keyword_docs]):
        m = doc.metadata
        if taken.get(m["episode_id"], 0) >= per_episode:
            continue
        taken[m["episode_id"]] = taken.get(m["episode_id"], 0) + 1
        hits.append(
            Hit(m["chunk_index"], m["episode_id"], m["episode_title"], m["start_ts"], m["end_ts"],
                doc.page_content, score)
        )
        if len(hits) >= top_k:
            break
    return hits


def list_episodes(store: Chroma) -> list[dict]:
    metas = store.get(include=["metadatas"])["metadatas"]
    counts: dict[int, dict] = {}
    for m in metas:
        ep = counts.setdefault(m["episode_id"], {"id": m["episode_id"], "title": m["episode_title"], "chunks": 0})
        ep["chunks"] += 1
    return sorted(counts.values(), key=lambda e: e["title"])
