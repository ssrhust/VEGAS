"""Lightweight structured logging helpers."""

from __future__ import annotations

import json
import logging
import time
from typing import Any, Mapping

from vegas_agent.runtime_config import settings


_LOGGER = logging.getLogger("vegas_agent")

if not logging.getLogger().handlers:
    logging.basicConfig(level=settings.log_level)


def log_node_event(
    node_name: str,
    state: Mapping[str, Any],
    started_at: float,
    success: bool,
    **extra: Any,
) -> None:
    evidence = state.get("evidence")
    evidence_count = len(evidence) if isinstance(evidence, list) else 0
    payload = {
        "node": node_name,
        "success": success,
        "latency_ms": round((time.perf_counter() - started_at) * 1000, 3),
        "evidence_count": evidence_count,
    }
    payload.update(extra)
    line = json.dumps(payload, ensure_ascii=False, default=str)
    if success:
        _LOGGER.info(line)
    else:
        _LOGGER.warning(line)
