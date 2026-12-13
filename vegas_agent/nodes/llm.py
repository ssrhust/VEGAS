"""Shared extraction-model client for the active pipeline nodes."""

from __future__ import annotations

from typing import Any

from langchain_openai import ChatOpenAI

from vegas_agent.runtime_config import settings

_llm: ChatOpenAI | None = None


def get_llm() -> ChatOpenAI:
    global _llm
    if _llm is None:
        kwargs: dict[str, Any] = {
            "model": settings.extraction_model_name,
            "temperature": 0.2,
            "timeout": settings.extraction_timeout_seconds,
        }
        if settings.extraction_api_key:
            kwargs["api_key"] = settings.extraction_api_key
        if settings.extraction_api_base:
            kwargs["base_url"] = settings.extraction_api_base
        if bool(getattr(settings, "extraction_streaming", False)):
            kwargs["streaming"] = True
        _llm = ChatOpenAI(**kwargs)
    return _llm
