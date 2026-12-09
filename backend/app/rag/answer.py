"""Build the prompt from retrieved chunks and stream the synthesized answer."""

import re
from collections.abc import Iterator

from openai import OpenAI

from app.rag.chroma_store import Hit

SYSTEM_PROMPT = """You are a research assistant for a library of podcast transcripts.
You are given excerpts retrieved from several episodes. Answer the user's question using ONLY these excerpts.

Write the answer in Markdown:
1. A short overall summary (2-4 sentences) of what was discussed on the topic.
2. "By episode": one bullet per relevant episode, naming the episode in bold and giving the key points, with the timestamp in parentheses, e.g. (00:12:40).
3. "Common themes and differences": where episodes agree, complement or disagree. Skip this section if only one episode is relevant.

Citations: every excerpt is labelled [1], [2], ... Cite the excerpts that support each claim inline using those numbers, e.g. "Banks stream transactions through Kafka [2][5]." Only cite numbers that appear in the excerpts; never invent a citation. Do NOT write your own "Sources" or "References" list at the end; the application appends it automatically.

Rules: do not invent facts that are not in the excerpts. Ignore excerpts that are not relevant to the question. If the excerpts do not cover the question, say so plainly."""


def numbered(hits: list[Hit]) -> list[tuple[int, Hit]]:
    """Number the chunks 1..n in the order they appear in the prompt (by episode, then timestamp)."""
    episodes: dict[int, list[Hit]] = {}
    for h in hits:
        episodes.setdefault(h.episode_id, []).append(h)
    ordered: list[Hit] = []
    for group in episodes.values():
        ordered.extend(sorted(group, key=lambda h: h.start_ts))
    return list(enumerate(ordered, start=1))


def build_context(hits: list[Hit]) -> str:
    """Group chunks by episode, in timestamp order, each labelled [n] so the model can cite it."""
    blocks: list[str] = []
    current: int | None = None
    for n, h in numbered(hits):
        if h.episode_id != current:
            blocks.append(f"### Episode: {h.episode_title}")
            current = h.episode_id
        blocks.append(f"[{n}] ({h.start_ts} - {h.end_ts})\n{h.text}")
    return "\n\n".join(blocks)


def sources_block(answer: str, hits: list[Hit]) -> str:
    """Markdown list of the excerpts the answer actually cited (built from data, not by the model)."""
    cited = {int(n) for n in re.findall(r"\[(\d+)\]", answer)}
    lines = [
        f"- [{n}] {h.episode_title} ({h.start_ts} - {h.end_ts})"
        for n, h in numbered(hits)
        if n in cited
    ]
    return "\n\n**Sources**\n" + "\n".join(lines) if lines else ""


def build_messages(history: list[dict], question: str, hits: list[Hit]) -> list[dict]:
    """System prompt + earlier chat turns + the question with the retrieved excerpts."""
    user = f"Transcript excerpts:\n\n{build_context(hits)}\n\n---\nQuestion: {question}"
    return [{"role": "system", "content": SYSTEM_PROMPT}, *history, {"role": "user", "content": user}]


def stream_answer(
    client: OpenAI, model: str, messages: list[dict], hits: list[Hit] | None = None
) -> Iterator[str]:
    stream = client.chat.completions.create(model=model, messages=messages, stream=True)
    full = ""
    for chunk in stream:
        if chunk.choices and chunk.choices[0].delta.content:
            full += chunk.choices[0].delta.content
            yield chunk.choices[0].delta.content
    if hits:
        tail = sources_block(full, hits)
        if tail:
            yield tail
