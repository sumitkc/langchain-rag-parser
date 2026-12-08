"""Turn podcast audio files into transcripts in the format the ingester expects.

Usage (from backend/):
    python -m app.rag.transcribe [audio_dir] [--force] [--ingest]

Each audio file store/audio/<name>.mp3 becomes store/transcripts/<name>.txt:

    00:01:10 - Speaker A:
    Today we are discussing ...

With --ingest the new transcripts are then embedded and added to the Chroma collection.

Speaker labels come from OpenAI's diarization model (Speaker A, Speaker B, ...). They are
consistent within one request, but a long file is split into pieces for upload, and the
labels of different pieces are not guaranteed to refer to the same person.
"""

import argparse
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

from openai import OpenAI, OpenAIError

from app.core.config import STORE_DIR, settings
from app.rag import chroma_store

AUDIO_EXTS = {".mp3", ".m4a", ".wav", ".mp4", ".mpeg", ".mpga", ".webm", ".ogg", ".flac", ".aac"}
MAX_UPLOAD_BYTES = 24 * 1024 * 1024  # API limit is 25 MB
SEGMENT_SECONDS = 1800  # split long audio into 30 minute pieces


@dataclass(frozen=True)
class Segment:
    start: float
    speaker: str
    text: str


def format_ts(seconds: float) -> str:
    s = int(max(0, seconds))
    return f"{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}"


def speaker_label(raw: str) -> str:
    raw = (raw or "").strip()
    if not raw:
        return "Speaker"
    return f"Speaker {raw}" if len(raw) <= 2 else raw  # "A" -> "Speaker A"; real names kept


def segments_to_transcript(segments: list[Segment]) -> str:
    """Merge consecutive segments by the same speaker into one turn, in the ingest format."""
    turns: list[tuple[float, str, list[str]]] = []
    for seg in sorted(segments, key=lambda s: s.start):
        text = seg.text.strip()
        if not text:
            continue
        label = speaker_label(seg.speaker)
        if turns and turns[-1][1] == label:
            turns[-1][2].append(text)
        else:
            turns.append((seg.start, label, [text]))
    return "\n\n".join(f"{format_ts(t)} - {label}:\n{' '.join(parts)}" for t, label, parts in turns) + "\n"


def _ffmpeg() -> str:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    import imageio_ffmpeg  # bundled static ffmpeg, no system install needed

    return imageio_ffmpeg.get_ffmpeg_exe()


def _run(args: list[str]) -> None:
    result = subprocess.run(args, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {result.stderr.strip()[-400:]}")


def prepare_audio(src: Path, workdir: Path) -> list[tuple[Path, float]]:
    """Shrink to mono 16 kHz 32 kbps mp3 (plenty for speech); split if still too big.

    Returns [(file, offset_seconds)] pieces to upload.
    """
    ffmpeg = _ffmpeg()
    small = workdir / "audio.mp3"
    _run([ffmpeg, "-y", "-i", str(src), "-vn", "-ac", "1", "-ar", "16000", "-b:a", "32k", str(small)])
    if small.stat().st_size <= MAX_UPLOAD_BYTES:
        return [(small, 0.0)]
    pattern = workdir / "part_%03d.mp3"
    _run([ffmpeg, "-y", "-i", str(small), "-f", "segment", "-segment_time", str(SEGMENT_SECONDS),
          "-c", "copy", str(pattern)])
    parts = sorted(workdir.glob("part_*.mp3"))
    return [(p, i * float(SEGMENT_SECONDS)) for i, p in enumerate(parts)]


def transcribe_audio(client: OpenAI, src: Path) -> list[Segment]:
    segments: list[Segment] = []
    with tempfile.TemporaryDirectory() as tmp:
        for part, offset in prepare_audio(src, Path(tmp)):
            with part.open("rb") as f:
                resp = client.audio.transcriptions.create(
                    model=settings.transcribe_model,
                    file=f,
                    response_format="diarized_json",
                    chunking_strategy="auto",
                )
            segments.extend(Segment(offset + s.start, s.speaker, s.text) for s in resp.segments)
    return segments


def transcribe_dir(client: OpenAI, audio_dir: Path, out_dir: Path, force: bool = False) -> dict[str, int]:
    stats = {"transcribed": 0, "skipped": 0, "failed": 0}
    files = sorted(p for p in audio_dir.iterdir() if p.suffix.lower() in AUDIO_EXTS)
    if not files:
        print(f"No audio files found in {audio_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    for path in files:
        target = out_dir / f"{path.stem}.txt"
        if target.exists() and not force:
            stats["skipped"] += 1
            print(f"  skipped    {path.name} (transcript exists; use --force to redo)")
            continue
        try:
            print(f"  transcribing {path.name} ...")
            segments = transcribe_audio(client, path)
            if not segments:
                raise RuntimeError("no speech detected")
            target.write_text(segments_to_transcript(segments), encoding="utf-8")
        except (OpenAIError, RuntimeError, OSError) as exc:
            print(f"  FAILED     {path.name}: {exc}")
            stats["failed"] += 1
            continue
        stats["transcribed"] += 1
        print(f"  wrote      {target.name}")
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Transcribe podcast audio into store/transcripts")
    parser.add_argument("audio_dir", nargs="?", default=str(STORE_DIR / "audio"))
    parser.add_argument("--force", action="store_true", help="re-transcribe even if a transcript exists")
    parser.add_argument("--ingest", action="store_true", help="add the transcripts to Chroma afterwards")
    args = parser.parse_args()

    audio_dir = Path(args.audio_dir)
    if not audio_dir.is_dir():
        sys.exit(f"Audio directory not found: {audio_dir}")
    if not settings.openai_api_key:
        sys.exit("OPENAI_API_KEY is not configured (backend/.env)")

    client = OpenAI(api_key=settings.openai_api_key)
    out_dir = Path(settings.transcripts_dir)
    print(f"Transcribing {audio_dir} -> {out_dir}")
    stats = transcribe_dir(client, audio_dir, out_dir, force=args.force)
    print(f"Transcription done: {stats}")

    if args.ingest:
        print(f"Ingesting {out_dir} -> {settings.chroma_dir}")
        print(f"Ingest done: {chroma_store.ingest_dir(chroma_store.get_vectorstore(), out_dir)}")


if __name__ == "__main__":
    main()
