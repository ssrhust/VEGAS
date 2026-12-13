"""Load the versioned VEGAS grounding skill used by each role session.

The offline evolution package edits this natural-language skill; online VEGAS
only reads the selected skill and keeps SAM3 execution deterministic.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

_MARKER_RE = re.compile(r"<!--\s*skill:([\w.\-]+)\s*-->")
_DEFAULT_PATH = Path(__file__).with_name("sam3_prompting_skill.md")


def skill_enabled() -> bool:
    if os.getenv("MM_EVENT_NO_SKILL_INLINE_ABLATION", "").strip().lower() in {"1", "true", "yes", "on"}:
        return False
    value = os.getenv("MM_EVENT_SKILL_ENABLED")
    if value is not None:
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return any(
        os.getenv(name, "").strip().lower() in {"1", "true", "yes", "on"}
        for name in ("MM_EVENT_INJECT_SKILL_GENERAL", "MM_EVENT_INJECT_SKILL_OBJECT")
    )


def load_skill_sections(*, prefixes: tuple[str, ...] = (), section_ids: tuple[str, ...] = ()) -> str:
    if not skill_enabled():
        return ""
    try:
        text = Path(os.getenv("MM_EVENT_SKILL_PATH", str(_DEFAULT_PATH))).read_text(encoding="utf-8")
    except OSError:
        return ""
    matches = list(_MARKER_RE.finditer(text))
    wanted = set(section_ids)
    parts: list[str] = []
    for index, match in enumerate(matches):
        section_id = match.group(1)
        if wanted and section_id not in wanted:
            continue
        if prefixes and not any(section_id.startswith(prefix) for prefix in prefixes):
            continue
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        body = re.sub(r"^#{1,6}[^\n]*\n", "", text[match.end():end].strip()).strip()
        if body:
            parts.append(f"[{section_id}]\n{body}")
    return "\n\n".join(parts)


def format_skill_block(title: str, body: str) -> str:
    if not body:
        return ""
    return f"\n========================================\n{title}\n========================================\n{body}\n"
