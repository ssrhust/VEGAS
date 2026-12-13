"""Client for the local SAM3 JSON-RPC service."""

from __future__ import annotations

import base64
import json
import logging
import urllib.error
from typing import Any
from urllib import request as urllib_request

logger = logging.getLogger("vegas_agent")


class Sam3Error(RuntimeError):
    """Raised when the SAM3 service returns an error."""


class Sam3Client:
    """Client for SAM3 through the local MCP-compatible server."""

    def __init__(self, endpoint: str, timeout: float = 120.0) -> None:
        self._endpoint = endpoint.rstrip("/")
        self._timeout = timeout
        self._request_id = 0

    def detect(
        self,
        image_bytes: bytes,
        prompt: str,
        *,
        threshold: float = 0.3,
    ) -> list[dict[str, Any]]:
        """Run detection and return ``class_name``, ``bbox`` and ``score``."""
        if not image_bytes or not prompt.strip():
            return []

        image_b64 = base64.b64encode(image_bytes).decode("ascii")
        self._request_id += 1
        payload = {
            "jsonrpc": "2.0",
            "method": "tools/call",
            "params": {
                "name": "sam3_detect",
                "arguments": {"image": image_b64, "prompt": prompt, "threshold": threshold},
            },
            "id": self._request_id,
        }
        return self._parse_response(self._post_json(f"{self._endpoint}/jsonrpc", payload))

    def close(self) -> None:
        """Keep the client API compatible; the HTTP client has no open handle."""

    @staticmethod
    def _parse_response(body: dict[str, Any]) -> list[dict[str, Any]]:
        if "error" in body:
            err = body["error"]
            raise Sam3Error(f"SAM3 error: {err.get('message', err)}")
        content = body.get("result", {}).get("content", [])
        if not content or not content[0].get("text"):
            return []
        detections = json.loads(content[0]["text"])
        return detections if isinstance(detections, list) else []

    def _post_json(self, url: str, payload: dict[str, Any]) -> dict[str, Any]:
        req = urllib_request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib_request.urlopen(req, timeout=self._timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.URLError as exc:
            raise Sam3Error(f"Connection failed: {exc}") from exc
        except OSError as exc:
            raise Sam3Error(f"Timeout: {exc}") from exc


_client_cache: dict[str, Sam3Client] = {}


def get_sam3_client(endpoint: str, *, timeout: float = 120.0) -> Sam3Client:
    """Return the cached local SAM3 client for an endpoint."""
    if endpoint not in _client_cache:
        _client_cache[endpoint] = Sam3Client(endpoint, timeout=timeout)
    return _client_cache[endpoint]
