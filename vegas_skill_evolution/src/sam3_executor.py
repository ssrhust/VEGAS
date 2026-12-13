"""SAM3 detection executor.

Provides:
  Sam3ExecutorBase   — ABC
  RealSam3Executor   — wraps the original Sam3Client (local MCP or remote Gradio)
  MockSam3Executor   — deterministic mock for pipeline testing

The executor's job is narrow: given an image path + text prompt, return a
Sam3Prediction. Box selection logic lives in the Evaluator, not here.
"""

from __future__ import annotations

import logging
import random
import threading
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from .schemas import Sam3Detection, Sam3Prediction

logger = logging.getLogger(__name__)

# Serialise GPU calls to avoid OOM when multiple threads share one GPU.
_DETECT_LOCK = threading.Lock()


# ---------------------------------------------------------------------------
# Base
# ---------------------------------------------------------------------------

class Sam3ExecutorBase(ABC):
    @abstractmethod
    def detect(
        self,
        image_path: Path,
        prompt: str,
        episode_id: str = "",
        threshold: float = 0.3,
    ) -> Sam3Prediction:
        """Run SAM3 detection and return a Sam3Prediction."""


# ---------------------------------------------------------------------------
# Real executor — adapted from vegas_agent/detection/sam3_client.py
# ---------------------------------------------------------------------------

class RealSam3Executor(Sam3ExecutorBase):
    """Wraps the original Sam3Client with the episode-level Sam3Prediction contract.

    Supports JSON-RPC and remote service modes. Set ``VEGAS_SAM3_MODE`` to
    ``remote`` for a non-JSON-RPC service; JSON-RPC is the default.
    """

    def __init__(
        self,
        endpoint: str = "",
        timeout: float = 120.0,
        serialise_gpu: bool = True,
        threshold: float = 0.3,
    ) -> None:
        self._endpoint = endpoint.rstrip("/")
        self._timeout = timeout
        self._serialise_gpu = serialise_gpu
        self._threshold = threshold
        self._client = _build_client(endpoint, timeout)

    def detect(
        self,
        image_path: Path,
        prompt: str,
        episode_id: str = "",
        threshold: float | None = None,
    ) -> Sam3Prediction:
        if threshold is None:
            threshold = self._threshold
        if not image_path.exists():
            logger.warning("Image not found: %s", image_path)
            return Sam3Prediction(
                episode_id=episode_id,
                prompt=prompt,
                error=f"Image not found: {image_path}",
            )
        image_bytes = image_path.read_bytes()
        try:
            if self._serialise_gpu:
                with _DETECT_LOCK:
                    raw = self._client.detect(image_bytes, prompt, threshold=threshold)
            else:
                raw = self._client.detect(image_bytes, prompt, threshold=threshold)
        except Exception as exc:
            logger.warning("SAM3 error episode=%s: %s", episode_id, exc)
            return Sam3Prediction(episode_id=episode_id, prompt=prompt, error=str(exc))

        detections = [Sam3Detection.from_dict(d) for d in raw if _valid_raw(d)]
        return Sam3Prediction(
            episode_id=episode_id,
            prompt=prompt,
            detections=detections,
        )


def _build_client(endpoint: str, timeout: float) -> Any:
    """Build a Sam3Client (imported lazily to keep this module standalone)."""
    # ---------------------------------------------------------------------------
    # Inline minimal Sam3Client — ported from vegas_agent/detection/sam3_client.py
    # to avoid cross-project imports.
    # ---------------------------------------------------------------------------
    import base64
    import json as _json
    import os
    import urllib.request as _req
    import urllib.error

    mode = os.environ.get("VEGAS_SAM3_MODE", "local").strip().lower()
    if mode not in {"local", "remote"}:
        mode = "local"

    class _Sam3Client:
        def __init__(self, ep: str, to: float, m: str) -> None:
            self._ep = ep
            self._to = to
            self._mode = m
            self._rid = 0

        def detect(self, image_bytes: bytes, prompt: str, *, threshold: float = 0.3) -> list[dict]:
            if not image_bytes or not prompt.strip():
                return []
            return self._local(image_bytes, prompt, threshold) if self._mode == "local" else self._remote(image_bytes, prompt, threshold)

        def _local(self, image_bytes: bytes, prompt: str, threshold: float) -> list[dict]:
            self._rid += 1
            payload = {
                "jsonrpc": "2.0", "method": "tools/call",
                "params": {"name": "sam3_detect", "arguments": {
                    "image": base64.b64encode(image_bytes).decode("ascii"),
                    "prompt": prompt, "threshold": threshold,
                }},
                "id": self._rid,
            }
            body = self._post(_json.dumps(payload).encode("utf-8"))
            if "error" in body:
                raise RuntimeError(f"SAM3: {body['error'].get('message', body['error'])}")
            content = body.get("result", {}).get("content", [])
            if not content:
                return []
            text = content[0].get("text", "")
            detections = _json.loads(text) if text else []
            return detections if isinstance(detections, list) else []

        def _remote(self, image_bytes: bytes, prompt: str, threshold: float) -> list[dict]:
            import re
            import time
            # upload
            boundary = "----FormBoundary7MA4YWxkTrZu0gW"
            body = (
                f"--{boundary}\r\nContent-Disposition: form-data; name=\"files\"; filename=\"image.png\"\r\n"
                f"Content-Type: image/png\r\n\r\n"
            ).encode() + image_bytes + f"\r\n--{boundary}--\r\n".encode()
            rq = _req.Request(f"{self._ep}/gradio_api/upload", data=body,
                              headers={"Content-Type": f"multipart/form-data; boundary={boundary}"}, method="POST")
            with _req.urlopen(rq, timeout=self._to) as r:
                fp = _json.loads(r.read())
            fp = str(fp[0]) if isinstance(fp, list) and fp else str(fp)
            # enqueue
            rq2 = _req.Request(f"{self._ep}/gradio_api/call/process_image",
                                data=_json.dumps({"data": [{"path": fp}, prompt], "event_data": None}).encode(),
                                headers={"Content-Type": "application/json"}, method="POST")
            with _req.urlopen(rq2, timeout=self._to) as r:
                eid = _json.loads(r.read()).get("event_id")
            # poll
            url = f"{self._ep}/gradio_api/call/process_image/{eid}"
            bbox_re = re.compile(r"对象\s*\d+\s*:\s*置信度\s*([\d.]+)%?,?\s*bbox\s*=\s*\[(\d+),\s*(\d+),\s*(\d+),\s*(\d+)\]")
            for _ in range(120):
                time.sleep(3)
                try:
                    raw = _req.urlopen(_req.Request(url), timeout=15).read().decode()
                    for line in raw.split("\n"):
                        if "process_completed" in line:
                            d = _json.loads(line.lstrip("data:").strip())
                            odata = d.get("output", {}).get("data", d.get("output", ""))
                            info_text = str(odata[1] if isinstance(odata, list) and len(odata) >= 2 else odata)
                            dets = []
                            for m in bbox_re.finditer(info_text):
                                sc = float(m.group(1)) / 100.0
                                if sc >= threshold:
                                    dets.append({"class_name": "", "bbox": [float(m.group(i)) for i in (2,3,4,5)], "score": sc})
                            return dets
                except Exception:
                    continue
            raise RuntimeError("Timeout waiting for SAM3 remote result")

        def _post(self, data: bytes) -> dict:
            rq = _req.Request(f"{self._ep}/jsonrpc", data=data, headers={"Content-Type": "application/json"}, method="POST")
            try:
                with _req.urlopen(rq, timeout=self._to) as r:
                    return _json.loads(r.read())
            except urllib.error.URLError as e:
                raise RuntimeError(f"SAM3 connection failed: {e}") from e

    return _Sam3Client(endpoint, timeout, mode)


def _valid_raw(d: Any) -> bool:
    bbox = d.get("bbox", [])
    return isinstance(bbox, list) and len(bbox) == 4 and all(c >= 0 for c in bbox)


# ---------------------------------------------------------------------------
# Mock executor
# ---------------------------------------------------------------------------

class MockSam3Executor(Sam3ExecutorBase):
    """Deterministic mock for pipeline testing — no GPU required.

    By default returns 1–3 random boxes. Pass ``fixed_detections`` to inject
    exact detections for unit tests.
    """

    def __init__(
        self,
        fixed_detections: list[dict[str, Any]] | None = None,
        n_detections: int = 2,
        image_size: tuple[int, int] = (512, 512),
    ) -> None:
        self._fixed = fixed_detections
        self._n = n_detections
        self._w, self._h = image_size

    def detect(
        self,
        image_path: Path,
        prompt: str,
        episode_id: str = "",
        threshold: float = 0.3,
    ) -> Sam3Prediction:
        if self._fixed is not None:
            raw = self._fixed
        else:
            raw = [self._random_box() for _ in range(self._n)]

        detections = [Sam3Detection.from_dict(d) for d in raw]
        return Sam3Prediction(
            episode_id=episode_id,
            prompt=prompt,
            detections=detections,
        )

    def _random_box(self) -> dict[str, Any]:
        x1 = random.randint(0, self._w - 50)
        y1 = random.randint(0, self._h - 50)
        x2 = x1 + random.randint(30, min(200, self._w - x1))
        y2 = y1 + random.randint(30, min(200, self._h - y1))
        return {"bbox": [x1, y1, x2, y2], "score": random.uniform(0.4, 0.95), "class_name": "mock"}
