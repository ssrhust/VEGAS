"""Local SAM3 HTTP service used by the VEGAS grounding client.

The SAM3 package is supplied by the runtime environment. This file only
provides model loading, image inference, and the small JSON-RPC protocol used
by ``vegas_agent.detection.sam3_client``.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import logging
import os
import sys
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import torch
from PIL import Image

logger = logging.getLogger("vegas.sam3")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(levelname)s: %(message)s")

_PROCESSOR: Any = None
_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
_RESOLUTION = 1008
_THRESHOLD = 0.3
_CACHE_HASH: bytes | None = None
_CACHE_STATE: Any = None
_CACHE_SIZE: tuple[int, int, float] | None = None


def load_model(weight_path: str, sam3_root: str | None = None) -> None:
    global _PROCESSOR
    weight = Path(weight_path).expanduser()
    if not weight.is_file():
        raise FileNotFoundError(f"SAM3 checkpoint not found: {weight}")
    if sam3_root:
        root = str(Path(sam3_root).expanduser().resolve())
        if root not in sys.path:
            sys.path.insert(0, root)
    from sam3 import build_sam3_image_model
    from sam3.model.sam3_image_processor import Sam3Processor

    logger.info("Loading SAM3 checkpoint on %s", _DEVICE)
    model = build_sam3_image_model(
        checkpoint_path=str(weight), load_from_HF=False, device=_DEVICE
    )
    model.eval()
    _PROCESSOR = Sam3Processor(
        model=model,
        resolution=_RESOLUTION,
        device=_DEVICE,
        confidence_threshold=_THRESHOLD,
    )
    logger.info("SAM3 is ready")


def detect(image_bytes: bytes, prompt: str, threshold: float) -> list[dict[str, Any]]:
    global _CACHE_HASH, _CACHE_STATE, _CACHE_SIZE
    if _PROCESSOR is None:
        raise RuntimeError("SAM3 model is not loaded")
    image_hash = hashlib.sha1(image_bytes).digest()
    if image_hash == _CACHE_HASH and _CACHE_STATE is not None and _CACHE_SIZE is not None:
        state = _CACHE_STATE
        width, height, scale = _CACHE_SIZE
        _PROCESSOR.reset_all_prompts(state)
    else:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        width, height = image.size
        max_dim = int(os.getenv("SAM3_MAX_DIM", "1008"))
        scale = min(1.0, max_dim / max(width, height)) if max_dim else 1.0
        processed = image.resize(
            (max(1, round(width * scale)), max(1, round(height * scale))), Image.BILINEAR
        ) if scale < 1.0 else image
        state = _PROCESSOR.set_image(processed)
        _CACHE_HASH, _CACHE_STATE, _CACHE_SIZE = image_hash, state, (width, height, scale)

    _PROCESSOR.set_confidence_threshold(threshold)
    state = _PROCESSOR.set_text_prompt(prompt, state)
    boxes, scores = state["boxes"], state["scores"]
    if isinstance(boxes, torch.Tensor):
        boxes = boxes.cpu().numpy()
    if isinstance(scores, torch.Tensor):
        scores = scores.cpu().numpy()
    output: list[dict[str, Any]] = []
    for box, score in zip(boxes, scores):
        score = float(score)
        if score < threshold:
            continue
        x1, y1, x2, y2 = [float(value) / scale for value in box.tolist()]
        x1, x2 = max(0.0, min(x1, width)), max(0.0, min(x2, width))
        y1, y2 = max(0.0, min(y1, height)), max(0.0, min(y2, height))
        if x2 > x1 and y2 > y1:
            output.append({"class_name": prompt, "bbox": [x1, y1, x2, y2], "score": score})
    return sorted(output, key=lambda item: item["score"], reverse=True)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt: str, *args: Any) -> None:
        logger.debug(fmt, *args)

    def _reply(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path == "/health":
            loaded = _PROCESSOR is not None
            self._reply(200, {"status": "ok" if loaded else "loading", "model_loaded": loaded})
        else:
            self._reply(404, {"error": "not found"})

    def do_POST(self) -> None:
        if self.path not in ("/jsonrpc", "/"):
            self._reply(404, {"error": "not found"})
            return
        request_id = None
        try:
            length = int(self.headers.get("Content-Length", "0"))
            request = json.loads(self.rfile.read(length))
            request_id = request.get("id")
            method = request.get("method", "")
            if method == "initialize":
                result = {"protocolVersion": "2024-11-05", "capabilities": {"tools": {}}, "serverInfo": {"name": "vegas-sam3", "version": "1.0"}}
            elif method == "tools/list":
                result = {"tools": [{"name": "sam3_detect", "description": "Detect objects with a text prompt.", "inputSchema": {"type": "object", "required": ["image", "prompt"], "properties": {"image": {"type": "string"}, "prompt": {"type": "string"}, "threshold": {"type": "number"}}}}]}
            elif method == "tools/call":
                args = request.get("params", {}).get("arguments", {})
                image = base64.b64decode(args.get("image", ""))
                prompt = str(args.get("prompt", "")).strip()
                if not image or not prompt:
                    raise ValueError("image and prompt are required")
                result = {"content": [{"type": "text", "text": json.dumps(detect(image, prompt, float(args.get("threshold", _THRESHOLD))))}]}
            else:
                self._reply(200, {"jsonrpc": "2.0", "error": {"code": -32601, "message": f"Method not found: {method}"}, "id": request_id})
                return
            self._reply(200, {"jsonrpc": "2.0", "result": result, "id": request_id})
        except Exception as exc:
            logger.error("SAM3 request failed: %s", exc)
            logger.debug(traceback.format_exc())
            self._reply(200, {"jsonrpc": "2.0", "error": {"code": -32603, "message": str(exc)}, "id": request_id})


def main() -> None:
    parser = argparse.ArgumentParser(description="Start the local VEGAS SAM3 service")
    parser.add_argument("--host", required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--weight", required=True, help="Path to the SAM3 checkpoint")
    parser.add_argument("--sam3-root", default=None, help="Optional path containing the installed sam3 package")
    parser.add_argument("--threshold", type=float, default=0.3)
    args = parser.parse_args()
    global _THRESHOLD
    _THRESHOLD = args.threshold
    load_model(args.weight, args.sam3_root)
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    logger.info("Listening on http://%s:%d", args.host, args.port)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.shutdown()


if __name__ == "__main__":
    main()
