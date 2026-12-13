"""Helpers for preserving structured stage data needed by downstream steps."""

from __future__ import annotations

import json
from copy import deepcopy
from typing import Any, Mapping


def make_json_safe(value: Any) -> Any:
    """Return a JSON-serializable clone, falling back to string conversion."""
    try:
        return json.loads(json.dumps(value, ensure_ascii=False))
    except Exception:
        if isinstance(value, Mapping):
            return {str(key): make_json_safe(item) for key, item in value.items()}
        if isinstance(value, list):
            return [make_json_safe(item) for item in value]
        return str(value)


def merge_stage_outputs(
    state: Mapping[str, Any],
    updates: Mapping[str, Any],
) -> dict[str, Any]:
    existing = state.get("stage_outputs")
    merged = deepcopy(existing) if isinstance(existing, dict) else {}
    for key, value in updates.items():
        merged[str(key)] = make_json_safe(value)
    return merged
