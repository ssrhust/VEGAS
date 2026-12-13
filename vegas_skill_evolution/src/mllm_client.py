"""Multimodal LLM client for prompt generation.

Provides:
  MLLMClientBase   — ABC with a single ``complete`` method
  OpenAICompatibleClient — real client using OpenAI-compatible chat API with base64 images
  MockMLLMClient   — deterministic mock for pipeline testing (no API calls)
"""

from __future__ import annotations

import base64
import json
import logging
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Base
# ---------------------------------------------------------------------------

class MLLMClientBase(ABC):
    @abstractmethod
    def complete(
        self,
        system: str,
        user_text: str,
        image_path: Path | None = None,
        max_tokens: int | None = None,
    ) -> str:
        """Send a (system, user) message with an optional image; return response text."""


# ---------------------------------------------------------------------------
# OpenAI-compatible real client
# ---------------------------------------------------------------------------

class OpenAICompatibleClient(MLLMClientBase):
    """OpenAI-compatible multimodal chat client.

    Works with any provider that follows the OpenAI chat-completions API,
    including hosted APIs and local OpenAI-compatible servers.
    """

    def __init__(
        self,
        model: str,
        api_key: str = "",
        base_url: str = "",
        timeout: float = 60.0,
        temperature: float = 0.2,
        max_tokens: int = 1024,
        image_format: str = "data_url",  # "data_url" | "raw_base64"
        thinking: dict | None = None,  # e.g. {"type": "disabled"} for thinking models
    ) -> None:
        self._model = model
        self._api_key = api_key
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._image_format = image_format
        self._thinking = thinking

    def complete(
        self,
        system: str,
        user_text: str,
        image_path: Path | None = None,
        max_tokens: int | None = None,
    ) -> str:
        content: list[dict[str, Any]] = []
        if image_path is not None:
            img_block = self._image_block(image_path)
            if img_block:
                content.append(img_block)
        content.append({"type": "text", "text": user_text})

        payload = {
            "model": self._model,
            "temperature": self._temperature,
            "max_tokens": max_tokens if max_tokens is not None else self._max_tokens,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": content},
            ],
        }
        if self._thinking is not None:
            # Disable model thinking so reasoning tokens don't consume the
            # output budget and truncate the actual content to empty.
            payload["thinking"] = self._thinking

        import urllib.request as _req
        import urllib.error

        body_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        request = _req.Request(
            f"{self._base_url}/chat/completions",
            data=body_bytes,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self._api_key}",
            },
        )
        # Retry transient network failures (TLS/SSL EOF, connection reset, timeout,
        # 5xx). A provider may occasionally drop the TLS connection mid-run; without
        # this the whole evolution crashes on a single blip (e.g. in curator.propose).
        last_err: Exception | None = None
        _MAX = 6
        for _attempt in range(_MAX):
            try:
                with _req.urlopen(request, timeout=self._timeout) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                choice = data["choices"][0]
                if choice.get("finish_reason") == "length":
                    logger.warning(
                        "MLLM output truncated (finish_reason=length, max_tokens=%s) "
                        "— JSON may be incomplete",
                        payload["max_tokens"],
                    )
                return choice["message"]["content"]
            except urllib.error.HTTPError as e:
                body = e.read().decode("utf-8", errors="replace")
                if 500 <= e.code < 600:   # transient server-side
                    last_err = RuntimeError(f"MLLM API error {e.code}: {body}")
                    logger.warning("MLLM %d (attempt %d/%d), retrying", e.code, _attempt + 1, _MAX)
                else:
                    raise RuntimeError(f"MLLM API error {e.code}: {body}") from e  # 4xx: no retry
            except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
                last_err = e
                logger.warning("MLLM transient network error (attempt %d/%d): %s",
                               _attempt + 1, _MAX, e)
            if _attempt < _MAX - 1:
                time.sleep(min(60.0, 5.0 * (2 ** _attempt)))   # 5,10,20,40,60 -> ~2min total
        raise RuntimeError(f"MLLM failed after {_MAX} retries: {last_err}")

    def _image_block(self, path: Path) -> dict[str, Any] | None:
        if not path.exists():
            logger.warning("Image not found: %s", path)
            return None
        suffix = path.suffix.lower()
        mime = {"jpg": "image/jpeg", "jpeg": "image/jpeg", "png": "image/png"}.get(
            suffix.lstrip("."), "image/jpeg"
        )
        encoded = base64.b64encode(path.read_bytes()).decode("ascii")
        if self._image_format == "raw_base64":
            url = encoded
        else:
            url = f"data:{mime};base64,{encoded}"
        return {"type": "image_url", "image_url": {"url": url}}

# ---------------------------------------------------------------------------
# Mock client — deterministic, no API calls
# ---------------------------------------------------------------------------

# Default prompt templates per role (mock fallbacks)
_ROLE_MOCK_PROMPTS: dict[str, str] = {
    "agent":       "the {verb}ing person",
    "item":        "{verb}ed object",
    "tool":        "tool in hand",
    "source":      "open container on ground",
    "destination": "container or surface ahead",
    "place":       "background scene",
    "coagent":     "other person in frame",
    "co-agent":    "other person in frame",
}


class MockMLLMClient(MLLMClientBase):
    """Deterministic mock client for pipeline testing.

    Generates PromptAction JSON from simple templates without any API call.
    """

    def __init__(self, latency_ms: float = 0.0) -> None:
        self._latency_ms = latency_ms

    def complete(
        self,
        system: str,
        user_text: str,
        image_path: Path | None = None,
        max_tokens: int | None = None,
    ) -> str:
        if self._latency_ms > 0:
            time.sleep(self._latency_ms / 1000.0)

        verb, role, text_hint, mode = _parse_user_text(user_text)
        prompt = self._make_prompt(verb, role, text_hint, mode)

        action = {
            "prompt": prompt,
            "prompt_type": "visual_description",
            "target_count": 1,
            "rationale": f"Mock: default template for role={role}",
            "retrieved_skill_ids": ["general.visible_form_bias", f"role.{role}"],
        }
        return json.dumps(action)

    def _make_prompt(self, verb: str, role: str, text_hint: str | None, mode: str) -> str:
        if mode == "oracle_target" and text_hint:
            return f"the {text_hint}"
        if text_hint and mode == "role_hint":
            return f"the {verb}ing {text_hint}"
        template = _ROLE_MOCK_PROMPTS.get(role, f"the {role}")
        gerund = _gerund(verb) if verb else role
        return template.format(verb=gerund)


def _parse_user_text(text: str) -> tuple[str, str, str | None, str]:
    """Extract verb, role, text_hint, mode from the user_text block."""
    verb = role = mode = ""
    text_hint: str | None = None
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("Event verb:"):
            verb = line.split(":", 1)[-1].strip()
        elif line.startswith("Target role:"):
            role = line.split(":", 1)[-1].strip()
        elif line.startswith("Semantic hint:"):
            text_hint = line.split(":", 1)[-1].strip() or None
        elif line.startswith("Mode:"):
            mode = line.split(":", 1)[-1].strip()
    return verb, role, text_hint, mode


def _gerund(verb: str) -> str:
    if not verb:
        return ""
    if verb.endswith("e") and not verb.endswith("ee"):
        return verb[:-1] + "ing"
    if (
        len(verb) >= 3
        and verb[-1] not in "aeiou"
        and verb[-2] in "aeiou"
        and verb[-3] not in "aeiou"
    ):
        return verb + verb[-1] + "ing"
    return verb + "ing"
