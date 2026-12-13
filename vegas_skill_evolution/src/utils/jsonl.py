"""Append JSONL records."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def append_jsonl(path: Path, record: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        obj = record.model_dump() if hasattr(record, "model_dump") else record
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")
