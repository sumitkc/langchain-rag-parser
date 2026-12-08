"""Parse timestamped transcripts and split them into chunks made of whole speaker turns.

Expected format:

    00:01:10 - Host:
    Today we are discussing real-time fraud detection.

    00:01:30 - Guest:
    Banks can use Kafka to capture transaction events.

An optional first line ``Title: My episode`` sets the episode title.
"""

import re
from dataclasses import dataclass
from functools import lru_cache

TURN_RE = re.compile(r"^(\d{1,2}:\d{2}:\d{2})\s*-\s*(.+?)\s*:\s*$")
TITLE_RE = re.compile(r"^Title:\s*(.+)$", re.IGNORECASE)


class TranscriptFormatError(ValueError):
    pass


@dataclass(frozen=True)
class Turn:
    ts: str
    speaker: str
    text: str


@dataclass(frozen=True)
class Chunk:
    text: str
    start_ts: str
    end_ts: str


def parse_transcript(raw: str) -> tuple[str | None, list[Turn]]:
    """Return (title or None, turns). Raises TranscriptFormatError with a line number."""
    title: str | None = None
    turns: list[Turn] = []
    ts = speaker = None
    buf: list[str] = []

    def flush():
        if ts is not None:
            text = " ".join(buf).strip()
            if text:
                turns.append(Turn(ts, speaker, text))

    for lineno, line in enumerate(raw.splitlines(), start=1):
        line = line.strip().lstrip("﻿")
        m = TURN_RE.match(line)
        if m:
            flush()
            ts, speaker, buf = m.group(1), m.group(2), []
        elif not line:
            continue
        elif ts is None:
            t = TITLE_RE.match(line)
            if t and title is None:
                title = t.group(1).strip()
            else:
                raise TranscriptFormatError(
                    f"line {lineno}: expected 'HH:MM:SS - Speaker:' but got {line[:60]!r}"
                )
        else:
            buf.append(line)
    flush()

    if not turns:
        raise TranscriptFormatError("no 'HH:MM:SS - Speaker:' turns found")
    return title, turns


@lru_cache
def _encoder():
    try:
        import tiktoken

        return tiktoken.get_encoding("cl100k_base")
    except Exception:  # offline / BPE file unavailable: fall back to a rough estimate
        return None


def count_tokens(text: str) -> int:
    enc = _encoder()
    return len(enc.encode(text)) if enc else max(1, len(text) // 4)


def _format(turn: Turn) -> str:
    return f"{turn.speaker}: {turn.text}"


def _split_long_turn(turn: Turn, max_tokens: int) -> list[Turn]:
    """Split a single oversized turn on sentence boundaries."""
    if count_tokens(_format(turn)) <= max_tokens:
        return [turn]
    pieces: list[Turn] = []
    current = ""
    for sentence in re.split(r"(?<=[.!?])\s+", turn.text):
        candidate = f"{current} {sentence}".strip()
        if current and count_tokens(f"{turn.speaker}: {candidate}") > max_tokens:
            pieces.append(Turn(turn.ts, turn.speaker, current))
            current = sentence
        else:
            current = candidate
    if current:
        pieces.append(Turn(turn.ts, turn.speaker, current))
    return pieces


def chunk_turns(turns: list[Turn], max_tokens: int = 400, overlap_turns: int = 1) -> list[Chunk]:
    """Greedily pack whole turns into chunks of at most ~max_tokens, overlapping by N turns."""
    pieces = [p for t in turns for p in _split_long_turn(t, max_tokens)]
    chunks: list[Chunk] = []
    current: list[Turn] = []
    current_tokens = 0
    fresh = 0  # turns in `current` not yet emitted in any chunk

    def emit():
        chunks.append(Chunk("\n".join(_format(t) for t in current), current[0].ts, current[-1].ts))

    for piece in pieces:
        tokens = count_tokens(_format(piece)) + 1
        if current and current_tokens + tokens > max_tokens:
            emit()
            current = current[-overlap_turns:] if overlap_turns else []
            current_tokens = sum(count_tokens(_format(t)) + 1 for t in current)
            if current_tokens + tokens > max_tokens:  # overlap would not fit
                current, current_tokens = [], 0
            fresh = 0
        current.append(piece)
        current_tokens += tokens
        fresh += 1
    if current and fresh:
        emit()
    return chunks


def is_question(turn: Turn) -> bool:
    """A turn counts as a question when it ends with a question mark."""
    return turn.text.rstrip().endswith("?")


def chunk_by_question(turns: list[Turn], max_tokens: int = 600) -> list[Chunk]:
    """One chunk per question, followed by every reply (from any number of speakers) until the
    next question starts.

    - Consecutive question turns stay together (the question has not been answered yet).
    - Anything before the first question (intro) and its replies form the first chunk.
    - A group larger than ``max_tokens`` is split with ``chunk_turns`` as a safety net.
    """
    groups: list[list[Turn]] = []
    answered = False  # does the current group already contain a non-question turn?
    for turn in turns:
        if groups and is_question(turn) and answered:
            groups.append([turn])
            answered = False
            continue
        if not groups:
            groups.append([])
        groups[-1].append(turn)
        if not is_question(turn):
            answered = True

    chunks: list[Chunk] = []
    for group in groups:
        text = "\n".join(_format(t) for t in group)
        if count_tokens(text) <= max_tokens:
            chunks.append(Chunk(text, group[0].ts, group[-1].ts))
        else:
            chunks.extend(chunk_turns(group, max_tokens=max_tokens, overlap_turns=0))
    return chunks
