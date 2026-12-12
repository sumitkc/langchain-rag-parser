"""Index the transcripts, then transcribe any new audio and index that too.

Usage (from backend/):
    python ingest_all.py

Runs `ingest.py`, then `audio_transcribe.py --ingest`. Audio files that already have a
transcript are not transcribed again, and unchanged transcripts are not re-embedded.
If the first step fails, the second does not run.
"""

import subprocess
import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent
STEPS = (
    ("Transcripts", ["ingest.py"]),
    ("Audio", ["audio_transcribe.py", "--ingest"]),
)


def main() -> None:
    for number, (name, command) in enumerate(STEPS, start=1):
        print(f"\n=== Step {number}/{len(STEPS)}: {name} ===", flush=True)
        result = subprocess.run([sys.executable, *command], cwd=BACKEND_DIR)
        if result.returncode != 0:
            sys.exit(result.returncode)


if __name__ == "__main__":
    main()
