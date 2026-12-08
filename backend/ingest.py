"""Ingest transcripts into Chroma via LangChain.

Usage (from backend/):
    python ingest.py [transcripts_dir] [--show-chunks] [--preview N] [--dry-run]

Unchanged files (same content hash) are skipped; changed files are re-ingested.
Each file prints a chunk summary before it is embedded and stored.
  --show-chunks  also print every chunk (speaker turns, timestamps, token count)
  --preview N    with --show-chunks, cut each chunk to N characters (0 = full text, default 300)
  --dry-run      only chunk and print; no OpenAI calls, nothing written to Chroma
"""

import argparse
import sys
from pathlib import Path

from langchain_core.documents import Document

from app.core.config import settings
from app.rag import chroma_store
from app.rag.chunking import TranscriptFormatError, count_tokens


def make_reporter(show_chunks: bool, preview: int):
    def report(path: Path, docs: list[Document]) -> None:
        tokens = [count_tokens(d.page_content) for d in docs]
        title = docs[0].metadata["episode_title"] if docs else "?"
        print(f"\n  {path.name}  \"{title}\"")
        if tokens:
            print(
                f"    {len(docs)} chunks | tokens min/avg/max = "
                f"{min(tokens)}/{sum(tokens) // len(tokens)}/{max(tokens)}"
            )
        if not show_chunks:
            return
        for doc, n in zip(docs, tokens):
            m = doc.metadata
            text = doc.page_content
            if preview and len(text) > preview:
                text = text[:preview].rstrip() + " ..."
            print(f"    --- chunk {m['chunk_index']}  [{m['start_ts']} - {m['end_ts']}]  {n} tokens")
            print("      " + text.replace("\n", "\n      "))

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest transcripts into Chroma")
    parser.add_argument("directory", nargs="?", default=settings.transcripts_dir)
    parser.add_argument("--show-chunks", action="store_true", help="print every chunk before it is stored")
    parser.add_argument("--preview", type=int, default=300, help="chars shown per chunk (0 = all)")
    parser.add_argument("--dry-run", action="store_true", help="chunk and print only; do not embed or store")
    args = parser.parse_args()

    directory = Path(args.directory)
    if not directory.is_dir():
        sys.exit(f"Transcript directory not found: {directory}")
    report = make_reporter(args.show_chunks or args.dry_run, args.preview)

    if args.dry_run:
        print(f"Dry run: chunking {directory} (nothing is embedded or stored)")
        total = 0
        for path in chroma_store.transcript_files(directory):
            try:
                _, docs = chroma_store.build_documents(path)
            except (TranscriptFormatError, OSError) as exc:
                print(f"  FAILED  {exc}")
                continue
            report(path, docs)
            total += len(docs)
        print(f"\nDry run done: {total} chunks.")
        return

    if not settings.openai_api_key:
        sys.exit("OPENAI_API_KEY is not configured (backend/.env)")
    store = chroma_store.get_vectorstore()
    print(f"Ingesting {directory} -> {settings.chroma_dir} (collection '{settings.chroma_collection}')")
    stats = chroma_store.ingest_dir(store, directory, on_chunks=report)
    print(f"\nDone: {stats}. Collection now has {len(store.get()['ids'])} chunks.")
    if stats["skipped"]:
        print("Skipped files are unchanged, so they were not re-chunked. Delete store/chroma to rebuild all.")


if __name__ == "__main__":
    main()
