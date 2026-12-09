# Intelligent RAG Parser

Ask questions across a library of podcast episodes and get one summary that draws on all of them.

> "What was discussed about Kafka across all episodes?" returns an overview, a per-episode breakdown with timestamps and inline citations, and the common themes and differences.

Transcripts (or audio, which is transcribed first) are split into chunks, embedded, and stored in a Chroma vector database. A question retrieves the best chunks from every episode, and an LLM writes the summary from them.

## How it works

```
AUDIO (optional)  mp3 → ffmpeg → OpenAI diarized transcription → store/transcripts/*.txt
INGEST            transcript → parse speaker turns → chunk (one per question + its replies) → OpenAI embeddings
                                   └→ Chroma (via LangChain): chunk text + vectors + episode/timestamp metadata
QUERY             question → embed ─→ vector top-40 ─┐
                           └→ keywords → BM25 top-40 ─┴→ RRF merge → max 4 chunks/episode → top 24
                  → prompt grouped by episode → gpt-4o-mini → streamed to the chat UI
```

- **Question-based chunking:** each chunk is one question plus every reply (from any number of speakers) until the next question, so retrieval and citations line up with real exchanges. See [Chunking](#chunking).
- **Hybrid search:** vector search finds matches by meaning, keyword search (BM25) catches exact terms, and Reciprocal Rank Fusion merges the two lists.
- **Per-episode cap:** at most 4 chunks per episode, so the answer covers many episodes instead of one.
- **Citations:** excerpts are numbered `[1]`, `[2]`, ... in the prompt, the model cites them inline, and a **Sources** list (episode and time range) is appended from the retrieved data, so it only lists excerpts the answer actually cited.
- **Re-runnable:** ingest hashes each file (plus the chunking settings) and skips unchanged ones. Changing the chunking settings re-ingests automatically.

## Stack

| Part | Technology |
|---|---|
| Backend | FastAPI (Python) |
| Vector DB | [Chroma](https://www.trychroma.com/) via LangChain (`langchain-chroma`, `OpenAIEmbeddings`) |
| Embeddings | OpenAI `text-embedding-3-small` |
| Answers | OpenAI `gpt-4o-mini` (streamed) |
| Transcription | OpenAI `gpt-4o-transcribe-diarize`, ffmpeg via `imageio-ffmpeg` |
| Frontend | Next.js + React chat UI |

## Project layout

```
backend/
  app/
    api/routes/      ask.py (POST /ask-streaming, /ask-text), episodes.py (GET /episodes), health.py
    rag/
      chunking.py      parse "HH:MM:SS - Speaker:" transcripts; question-based and token-based chunking
      chroma_store.py  Chroma store: ingest + hybrid search (vector + BM25, RRF, per-episode cap)
      answer.py        prompt building, citations and streaming
      transcribe.py    CLI: audio → transcripts (→ Chroma with --ingest)
    core/config.py     settings (env overridable)
  main.py            FastAPI app (uvicorn main:app)
  ingest.py          CLI: transcripts → Chroma (--show-chunks, --dry-run)
  tests/             pytest suite
frontend/            Next.js chat UI
store/
  transcripts/       .txt/.md transcripts (25 samples included)
  audio/             audio files (5 short samples included)
  chroma/            generated vector database (git-ignored)
```

## Setup

You need Python 3.12 or 3.13, Node.js, and an OpenAI API key. Python 3.15 does not work yet: Chroma depends on `onnxruntime`, which has no wheel for it.

**Backend** (from `backend/`, Windows cmd):
```
py -3.13 -m venv .venv
.venv\Scripts\python -m pip install -r requirements-dev.txt
```
Create `backend/.env`:
```
OPENAI_API_KEY=sk-...
```

**Frontend** (from `frontend/`):
```
npm install
copy .env.local.example .env.local
```

## Usage

### 1. Add transcripts and index them

Put transcripts in `store/transcripts/` in this format:

```
00:01:10 - Host:
Today we are discussing real-time fraud detection.

00:01:30 - Guest:
Banks can use Kafka to capture transaction events.
```

An optional first line `Title: My Episode` sets the title. Otherwise it comes from the filename (`03_real_time_fraud.txt` becomes "Real Time Fraud").

Then, from `backend/`:
```
.venv\Scripts\python ingest.py                  # chunk, embed and store
.venv\Scripts\python ingest.py --show-chunks    # also print every chunk before it is stored
.venv\Scripts\python ingest.py --dry-run        # chunk and print only: no OpenAI calls, nothing stored
```
`--preview N` limits how many characters of each chunk are printed (`--preview 0` prints all of it). In VS Code you can use the **Backend: Ingest Transcripts** run config.

To rebuild from scratch, delete `store/chroma` and re-run ingest.

### 2. Or start from audio

Put audio files (mp3, m4a, wav, mp4, flac...) in `store/audio/`, then:
```
.venv\Scripts\python -m app.rag.transcribe --ingest
```
This transcribes each file with speaker labels (Speaker A, Speaker B), writes `store/transcripts/<name>.txt`, and adds it to Chroma. Files that already have a transcript are skipped. Use `--force` to redo them. In VS Code, use **Backend: Transcribe Audio + Ingest**.

Notes: audio over 25 MB is compressed and split into 30-minute pieces, and speaker labels may not match across pieces. Transcription is billed by OpenAI per audio minute.

### 3. Run the app

```
# backend/
.venv\Scripts\uvicorn main:app --reload     # http://127.0.0.1:8000

# frontend/
npm run dev                                 # http://localhost:3000
```
Or use the **Full Stack: Backend + Frontend** compound launch config in VS Code. Then ask a question in the chat, for example:

- "What was discussed about Kafka across all episodes?"
- "Summarise what the episodes said about false positives."

## Chunking

Set with `CHUNK_STRATEGY` (see [Configuration](#configuration)).

- **`question` (default):** a turn that ends with `?` starts a new chunk. The chunk keeps every reply, from any number of speakers, until the next question. Consecutive questions stay together, and whatever precedes the first question (the intro) forms the first chunk. A group longer than `CHUNK_QA_MAX_TOKENS` is split by size as a safety net.
- **`tokens`:** packs whole speaker turns into chunks of up to `CHUNK_MAX_TOKENS`, repeating `CHUNK_OVERLAP_TURNS` turn(s) at the start of the next chunk. It works on any transcript, with or without questions.

Chunking runs locally and makes no API calls. Only embedding the chunks calls OpenAI.

Known limits of `question`: it only looks at the end of a turn, so a question followed by more text in the same turn ("What about X? Customers hate Y.") does not start a new chunk, and the sign-off at the end of an episode lands in the last chunk.

## API

| Endpoint | Description |
|---|---|
| `POST /ask-streaming` | Body `{"messages": [{"role": "user", "content": "..."}]}`. Streams the summary as plain text. |
| `POST /ask-text` | Same input, returns `{"answer": "..."}` as JSON. |
| `GET /episodes` | Lists indexed episodes with chunk counts. |
| `GET /health` | Health check. |

## Configuration

Set these in `backend/.env` (all optional except the key):

| Variable | Default | Meaning |
|---|---|---|
| `OPENAI_API_KEY` | none | Required |
| `OPENAI_MODEL` | `gpt-4o-mini` | Model that writes the answer |
| `TRANSCRIBE_MODEL` | `gpt-4o-transcribe-diarize` | Audio transcription model |
| `EMBEDDING_MODEL` | `text-embedding-3-small` | OpenAI embedding model |
| `TOP_K` | `24` | Chunks sent to the LLM |
| `MAX_CHUNKS_PER_EPISODE` | `4` | Cap per episode |
| `CHROMA_DIR` | `store/chroma` | Chroma persistence directory |
| `CHROMA_COLLECTION` | `podcast_chunks` | Chroma collection name |
| `CHUNK_STRATEGY` | `question` | `question` = one chunk per question plus all replies until the next question; `tokens` = pack speaker turns up to `CHUNK_MAX_TOKENS` |
| `CHUNK_QA_MAX_TOKENS` | `600` | `question` strategy: safety cap, a longer Q&A group is split |
| `CHUNK_MAX_TOKENS` | `150` | `tokens` strategy: max tokens per chunk |
| `CHUNK_OVERLAP_TURNS` | `1` | `tokens` strategy: turns repeated at the start of the next chunk |
| `TRANSCRIPTS_DIR` | `store/transcripts` | Where transcripts live |
| `CORS_ORIGINS` | `http://localhost:3000,http://127.0.0.1:3000` | Allowed frontend origins (comma-separated; must match the address in your browser exactly) |

Changing the chunking settings re-ingests the affected files automatically. If you change the embedding model, delete `store/chroma` and re-run ingest, because vectors from different models can't be compared.

## Tests

From `backend/`:
```
.venv\Scripts\python -m pytest
```
The tests use fake embeddings and a fake chat client with an in-memory Chroma store, so they run offline and cost nothing.

## Privacy

Transcript text and audio are sent to OpenAI for embedding, transcription and answering. Don't index material you aren't allowed to share with that service. `backend/.env` is git-ignored, so keep your API key there.
