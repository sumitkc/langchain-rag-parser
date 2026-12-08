from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from langchain_chroma import Chroma
from openai import OpenAI, OpenAIError

from app.api.deps import get_chroma_store, get_openai_client
from app.core.config import settings
from app.rag.answer import build_messages, sources_block, stream_answer
from app.rag import chroma_store
from app.schemas.chat import AskRequest, AskResult

router = APIRouter(tags=["ask"])

NO_DATA_MESSAGE = (
    "No podcast transcripts have been indexed yet. "
    "Add transcripts to store/transcripts and run `python ingest.py` from the backend folder."
)


def _prepare(body: AskRequest, client: OpenAI, store: Chroma) -> tuple[list[dict], list] | None:
    """Retrieve relevant chunks for the latest user message and build the LLM messages.

    Returns None when nothing has been indexed.
    """
    if body.messages[-1].role != "user":
        raise HTTPException(status_code=422, detail="The last message must be from the user")
    question = body.messages[-1].content
    history = [m.model_dump() for m in body.messages[:-1]]
    try:
        hits = chroma_store.search(store, question)
    except OpenAIError as exc:
        raise HTTPException(status_code=502, detail=f"OpenAI request failed: {exc}") from exc
    if not hits:
        return None
    return build_messages(history, question, hits), hits


@router.post("/ask-text", response_model=AskResult)
def ask_result(
    body: AskRequest,
    client: OpenAI = Depends(get_openai_client),
    store: Chroma = Depends(get_chroma_store),
):
    """Return the answer (grounded in the transcripts) as JSON."""
    prepared = _prepare(body, client, store)
    if prepared is None:
        return AskResult(answer=NO_DATA_MESSAGE)
    messages, hits = prepared
    try:
        response = client.chat.completions.create(model=settings.openai_model, messages=messages)
    except OpenAIError as exc:
        raise HTTPException(status_code=502, detail=f"OpenAI request failed: {exc}") from exc

    answer = response.choices[0].message.content or ""
    return AskResult(answer=answer + sources_block(answer, hits))


@router.post("/ask-streaming")
def ask(
    body: AskRequest,
    client: OpenAI = Depends(get_openai_client),
    store: Chroma = Depends(get_chroma_store),
):
    """Search all transcripts and stream a cross-episode summary as plain text."""
    prepared = _prepare(body, client, store)
    if prepared is None:
        return StreamingResponse(iter([NO_DATA_MESSAGE]), media_type="text/plain; charset=utf-8")

    messages, hits = prepared

    def token_stream():
        try:
            yield from stream_answer(client, settings.openai_model, messages, hits)
        except OpenAIError as exc:
            yield f"\n\n[Error: OpenAI request failed: {exc}]"

    return StreamingResponse(token_stream(), media_type="text/plain; charset=utf-8")
