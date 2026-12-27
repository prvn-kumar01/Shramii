"""Validate all 10 fine-tuning JSONL examples against the live ExtractedVisitDetails schema."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.schemas import ExtractedVisitDetails


def validate_file(path: Path) -> int:
    lines = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not lines:
        raise ValueError("JSONL file is empty.")
    languages: dict[str, int] = {}
    for idx, line in enumerate(lines, start=1):
        row = json.loads(line)
        msgs = row.get("messages")
        if not isinstance(msgs, list) or len(msgs) != 3:
            raise ValueError(f"Line {idx}: expected 3 messages (system, user, assistant).")
        assistant_json = json.loads(msgs[2]["content"])
        parsed = ExtractedVisitDetails.model_validate(assistant_json)
        languages[parsed.language] = languages.get(parsed.language, 0) + 1
    print(f"OK: validated {len(lines)} JSONL samples against ExtractedVisitDetails.")
    print(f"Language mix: {languages}")
    return len(lines)


if __name__ == "__main__":
    target = PROJECT_ROOT / "data" / "finetune_samples.jsonl"
    validate_file(target)
