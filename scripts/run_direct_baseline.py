"""One-call multimodal baseline for evaluation.

The controller receives the available text, image, caption, event labels,
allowed roles, and output schema in one prompt. It predicts the complete event
record without STAE, SAM3, or the grounding skill.

Example:
    python scripts/run_direct_baseline.py \
        --gold data/multimedia.jsonl \
        --image-root /path/to/images \
        --out outputs/direct_baseline/predictions.jsonl \
        --model <multimodal-model>
"""

from __future__ import annotations

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv

load_dotenv(PROJECT_ROOT / ".env", override=True)

from vegas_agent.ontology import (
    get_allowed_image_roles,
    get_allowed_text_roles,
    get_supported_event_types,
)
from vegas_agent.schemas import extract_json_object
from vegas_agent.utils.image_caption import get_image_caption


EVENT_TYPES = get_supported_event_types()


def _event_list() -> str:
    return "\n".join(f"{index}. {event_type}" for index, event_type in enumerate(EVENT_TYPES, 1))


def _role_list() -> str:
    rows = []
    for event_type in EVENT_TYPES:
        rows.append(
            f"{event_type}: "
            f"text_roles={get_allowed_text_roles(event_type)}, "
            f"image_roles={get_allowed_image_roles(event_type)}"
        )
    return "\n".join(rows)


EVENT_LIST = _event_list()
ROLE_LIST = _role_list()


def _encode_image(path: str | Path) -> tuple[str, int, int, int, int]:
    """Encode an aspect-preserving image and return encoded and original sizes."""
    from io import BytesIO

    from PIL import Image

    with Image.open(path) as image:
        original_width, original_height = image.size
        resized = image.convert("RGB")
        resized.thumbnail((1000, 1000), Image.Resampling.LANCZOS)
        buffer = BytesIO()
        resized.save(buffer, format="JPEG", quality=90)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}", resized.width, resized.height, original_width, original_height


def _build_prompt(
    sample: dict[str, Any],
    *,
    has_text: bool,
    has_image: bool,
    image_width: int,
    image_height: int,
    caption: str,
) -> str:
    words = sample.get("words") or []
    numbered_words = " ".join(f"[{index}]{token}" for index, token in enumerate(words))
    parts = [
        "You are a multimedia event extraction system. From the inputs below, "
        "identify the SINGLE main event and extract its arguments in ONE pass.",
        "",
        "=== Event types (pick exactly one) ===",
        EVENT_LIST,
        "",
        "=== Allowed roles per event type (role names only) ===",
        ROLE_LIST,
        "",
    ]
    if has_text:
        parts.extend(
            [
                f"=== Sentence (raw_text) ===\n{sample.get('text', '')}",
                f"=== Numbered tokens ([i] is the token index) ===\n{numbered_words}",
                "",
            ]
        )
    if caption:
        parts.extend([f"=== Image caption ===\n{caption}", ""])
    if has_image:
        parts.extend(
            [
                f"=== Image ===\n(attached; dimensions {image_width} x {image_height} pixels)",
                "",
            ]
        )

    parts.extend(
        [
            "=== Output requirements ===",
            "- event_type: one allowed label.",
        ]
    )
    if has_text:
        parts.extend(
            [
                "- trigger: the verbatim trigger word from raw_text and its token span "
                "(start inclusive, end exclusive).",
                "- text_arguments: extract each stated role as its shortest head span; "
                "start is inclusive and end is exclusive.",
            ]
        )
    if has_image:
        parts.append(
            "- image_arguments: extract each visibly present role as a bounding box "
            "[x1,y1,x2,y2] in image pixel coordinates with a top-left origin."
        )
    parts.append("Omit unsupported roles. Return JSON only:")

    schema: dict[str, Any] = {"event_type": "...", "trigger": None}
    if has_text:
        schema["trigger"] = {"text": "...", "start": 0, "end": 1}
        schema["text_arguments"] = [
            {"role": "...", "text": "...", "start": 0, "end": 1}
        ]
    if has_image:
        schema["image_arguments"] = [{"role": "...", "bbox": [0, 0, 0, 0]}]
    parts.append(json.dumps(schema, ensure_ascii=False))
    return "\n".join(parts)


def _make_client(api_key: str, base_url: str):
    from openai import OpenAI

    return OpenAI(
        api_key=api_key or os.environ.get("OPENAI_API_KEY", ""),
        base_url=base_url or os.environ.get("OPENAI_BASE_URL") or None,
    )


def _normalize_text_arguments(value: Any) -> list[dict[str, Any]]:
    arguments = []
    for item in value or []:
        if not isinstance(item, dict):
            continue
        start, end = item.get("start"), item.get("end")
        role = str(item.get("role") or "").strip()
        text = str(item.get("text") or "").strip()
        if role and text and isinstance(start, int) and isinstance(end, int) and 0 <= start < end:
            arguments.append(
                {
                    "role": role,
                    "text": text,
                    "start": start,
                    "end": end,
                }
            )
    return arguments


def _normalize_image_arguments(
    value: Any,
    *,
    encoded_width: int,
    encoded_height: int,
    original_width: int,
    original_height: int,
) -> list[dict[str, Any]]:
    arguments = []
    for item in value or []:
        if not isinstance(item, dict):
            continue
        bbox = item.get("bbox")
        role = str(item.get("role") or "").strip()
        if not role or not isinstance(bbox, list) or len(bbox) != 4:
            continue
        try:
            coords = [float(coordinate) for coordinate in bbox]
        except (TypeError, ValueError):
            continue
        if not all(math.isfinite(coordinate) for coordinate in coords):
            continue
        x1, y1, x2, y2 = coords
        x1, x2 = sorted((x1, x2))
        y1, y2 = sorted((y1, y2))
        if encoded_width <= 0 or encoded_height <= 0:
            continue
        x_scale = original_width / encoded_width
        y_scale = original_height / encoded_height
        x1 = max(0.0, min(float(original_width), x1 * x_scale))
        x2 = max(0.0, min(float(original_width), x2 * x_scale))
        y1 = max(0.0, min(float(original_height), y1 * y_scale))
        y2 = max(0.0, min(float(original_height), y2 * y_scale))
        if x2 <= x1 or y2 <= y1:
            continue
        arguments.append({"role": role, "bbox": [x1, y1, x2, y2]})
    return arguments


def run_one(
    sample: dict[str, Any],
    *,
    image_root: str | Path,
    model: str,
    api_key: str,
    base_url: str,
    temperature: float,
    max_tokens: int,
) -> dict[str, Any]:
    has_text = bool(str(sample.get("text") or "").strip())
    image_name = str(sample.get("image") or "")
    has_image = bool(image_name)
    caption = ""
    image_width = image_height = original_width = original_height = 0
    content: list[dict[str, Any]] = []
    image_error = ""

    if has_image:
        image_path = Path(image_root) / image_name
        try:
            data_url, image_width, image_height, original_width, original_height = _encode_image(image_path)
            caption = get_image_caption(image_path)
            content.append({"type": "image_url", "image_url": {"url": data_url}})
        except (OSError, ValueError) as exc:
            has_image = False
            image_error = f"image_load_failed: {exc}"

    if image_error:
        return {
            "id": str(sample.get("id") or ""),
            "prediction": {"event_type": "", "trigger": None, "text_arguments": [], "image_arguments": []},
            "_meta": {
                "model": model,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "n_text_args": 0,
                "n_image_args": 0,
                "latency": 0.0,
                "error": image_error,
            },
        }

    prompt = _build_prompt(
        sample,
        has_text=has_text,
        has_image=has_image,
        image_width=image_width,
        image_height=image_height,
        caption=caption,
    )
    content.insert(0, {"type": "text", "text": prompt})

    started_at = time.perf_counter()
    parsed: dict[str, Any] = {}
    error = ""
    for attempt in range(3):
        try:
            client = _make_client(api_key, base_url)
            endpoint = base_url or os.environ.get("OPENAI_BASE_URL", "")
            extra = (
                {"extra_body": {"thinking": {"type": "disabled"}}}
                if "bigmodel" in endpoint or "GLM" in model.upper()
                else {}
            )
            response = client.chat.completions.create(
                model=model,
                temperature=temperature,
                max_tokens=max_tokens,
                messages=[{"role": "user", "content": content}],
                **extra,
            )
            raw = response.choices[0].message.content or ""
            parsed = extract_json_object(raw) or {}
            error = ""
            break
        except Exception as exc:  # Provider SDKs expose heterogeneous errors.
            error = str(exc)
            if attempt < 2:
                time.sleep(2 * (attempt + 1))

    text_arguments = _normalize_text_arguments(parsed.get("text_arguments")) if has_text else []
    image_arguments = (
        _normalize_image_arguments(
            parsed.get("image_arguments"),
            encoded_width=image_width,
            encoded_height=image_height,
            original_width=original_width,
            original_height=original_height,
        )
        if has_image
        else []
    )
    trigger = parsed.get("trigger") if isinstance(parsed.get("trigger"), dict) else None
    normalized_trigger = None
    if trigger and isinstance(trigger.get("start"), int):
        normalized_trigger = {
            "text": str(trigger.get("text") or ""),
            "start": trigger["start"],
            "end": trigger.get("end"),
        }

    return {
        "id": str(sample.get("id") or ""),
        "prediction": {
            "event_type": str(parsed.get("event_type") or ""),
            "trigger": normalized_trigger,
            "text_arguments": text_arguments,
            "image_arguments": image_arguments,
        },
        "_meta": {
            "model": model,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "n_text_args": len(text_arguments),
            "n_image_args": len(image_arguments),
            "latency": round(time.perf_counter() - started_at, 2),
            "error": error or None,
        },
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the one-call multimodal baseline.")
    parser.add_argument("--gold", required=True, help="JSONL evaluation input.")
    parser.add_argument("--image-root", required=True, help="Directory containing source images.")
    parser.add_argument("--out", required=True, help="Prediction JSONL output.")
    parser.add_argument("--model", default=os.environ.get("OPENAI_MODEL", "gpt-4o-mini"))
    parser.add_argument("--api-base", default="", help="Override OPENAI_BASE_URL.")
    parser.add_argument("--api-key", default="", help="Override OPENAI_API_KEY.")
    parser.add_argument("--temperature", type=float, default=0.2, help="Sampling temperature.")
    parser.add_argument("--max-tokens", type=int, default=1500, help="Maximum response tokens.")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--workers", type=int, default=3)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    samples = [
        json.loads(line)
        for line in Path(args.gold).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if args.limit > 0:
        samples = samples[: args.limit]

    output_path = Path(args.out)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[Direct baseline] model={args.model} samples={len(samples)}")

    errors = 0
    with output_path.open("w", encoding="utf-8") as output, ThreadPoolExecutor(
        max_workers=max(1, args.workers)
    ) as pool:
        futures = {
            pool.submit(
                run_one,
                sample,
                image_root=args.image_root,
                model=args.model,
                api_key=args.api_key,
                base_url=args.api_base,
                temperature=args.temperature,
                max_tokens=args.max_tokens,
            ): sample
            for sample in samples
        }
        for index, future in enumerate(as_completed(futures), 1):
            record = future.result()
            output.write(json.dumps(record, ensure_ascii=False) + "\n")
            output.flush()
            metadata = record["_meta"]
            if metadata["error"]:
                errors += 1
            print(
                f"[{index}/{len(samples)}] "
                f"event={record['prediction']['event_type'] or '-'} "
                f"text_args={metadata['n_text_args']} "
                f"image_args={metadata['n_image_args']} "
                f"latency={metadata['latency']}s"
            )

    print(f"[saved] {output_path} errors={errors}/{len(samples)}")
    print(
        "Score with scripts/score_text.py, scripts/score_image.py, "
        "or scripts/score_multimedia.py."
    )


if __name__ == "__main__":
    main()
