from __future__ import annotations

import argparse
from contextlib import ExitStack, contextmanager
from dataclasses import replace
import json
from pathlib import Path
import sys
from typing import Any, Iterator, Mapping
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _load_project_dotenv() -> bool:
    dotenv_path = PROJECT_ROOT / ".env"
    if not dotenv_path.exists():
        return False
    try:
        from dotenv import load_dotenv
    except ImportError:
        return False
    return bool(load_dotenv(dotenv_path=dotenv_path, override=False))


_DOTENV_LOADED = _load_project_dotenv()

import vegas_agent.nodes.candidate_typing as candidate_typing_module
import vegas_agent.nodes.image_argument_extraction as image_argument_extraction_module
import vegas_agent.nodes.interactive_sam3_grounding as sam3_grounding_module
import evaluation.m2e2_adapter as m2e2_adapter_module
import vegas_agent.runtime_config as runtime_config
from vegas_agent.graph import build_graph
from evaluation.m2e2_adapter import (
    agent_output_to_m2e2_prediction,
    extract_m2e2_gold_record,
    get_m2e2_sample_id,
    m2e2_sample_to_agent_state,
)


def load_m2e2_samples(path: str | Path) -> list[dict[str, Any]]:
    input_path = Path(path)
    text = input_path.read_text(encoding="utf-8")
    if input_path.suffix.lower() == ".jsonl":
        samples: list[dict[str, Any]] = []
        for line in text.splitlines():
            payload = line.strip()
            if not payload:
                continue
            data = json.loads(payload)
            if isinstance(data, dict):
                samples.append(data)
        return samples

    data = json.loads(text)
    if isinstance(data, list):
        return [item for item in data if isinstance(item, dict)]
    if isinstance(data, dict):
        for key in ("samples", "data", "items"):
            value = data.get(key)
            if isinstance(value, list):
                return [item for item in value if isinstance(item, dict)]
        return [data]
    raise ValueError(f"Unsupported input payload in {input_path}")


def append_jsonl_record(path: str | Path, record: Mapping[str, Any]) -> None:
    target_path = Path(path)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    with target_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(dict(record), ensure_ascii=False) + "\n")
        handle.flush()


def safe_write_summary(path: str | Path, summary_obj: Mapping[str, Any]) -> None:
    target_path = Path(path)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    target_path.write_text(json.dumps(dict(summary_obj), ensure_ascii=False, indent=2), encoding="utf-8")


def read_existing_processed_ids(output_dir: str | Path) -> set[str]:
    target_dir = Path(output_dir)
    processed: set[str] = set()
    for filename, id_key in (("predictions.jsonl", "id"), ("errors.jsonl", "sample_id")):
        path = target_dir / filename
        if not path.exists():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            payload = line.strip()
            if not payload:
                continue
            try:
                record = json.loads(payload)
            except json.JSONDecodeError:
                continue
            if not isinstance(record, Mapping):
                continue
            value = record.get(id_key)
            if value is not None and str(value).strip():
                processed.add(str(value).strip())
    return processed


def initialize_output_paths(output_dir: str | Path) -> dict[str, str]:
    target_dir = Path(output_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    files = {
        "predictions": str(target_dir / "predictions.jsonl"),
        "errors": str(target_dir / "errors.jsonl"),
        "summary": str(target_dir / "summary.json"),
        "per_sample_metrics": str(target_dir / "per_sample_metrics.jsonl"),
    }
    for key in ("predictions", "errors", "per_sample_metrics"):
        Path(files[key]).touch()
    return files




def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run offline M2E2-style evaluation with sanitized agent inputs.")
    parser.add_argument("--input", required=True, help="Path to a JSON or JSONL file containing M2E2-format samples.")
    parser.add_argument("--image-root", required=True, help="Root directory that contains sample image files.")
    parser.add_argument("--limit", type=int, default=10000, help="Number of samples to evaluate.")
    parser.add_argument("--output-dir", required=True, help="Directory where evaluation artifacts will be saved.")
    parser.add_argument("--resume", action="store_true", help="Skip sample ids already present in predictions/errors.")
    parser.add_argument(
        "--output-bbox-coordinate-system",
        choices=("raw_image", "compressed_image", "both"),
        default=None,
        help="Coordinate system for prediction image bboxes; defaults to MM_EVENT_OUTPUT_BBOX_COORDINATE_SYSTEM.",
    )
    parser.add_argument(
        "--sam3",
        action="store_true",
        help="Enable SAM3 interactive grounding for image arguments.",
    )
    parser.add_argument(
        "--sam3-endpoint",
        default="",
        help="SAM3 endpoint URL (required when --sam3 is enabled).",
    )
    args = parser.parse_args()
    return args


def _build_runtime_overrides(args: argparse.Namespace | None) -> dict[str, Any]:
    if args is None:
        return {}
    overrides: dict[str, Any] = {}
    output_bbox_coordinate_system = str(getattr(args, "output_bbox_coordinate_system", "") or "").strip()
    if output_bbox_coordinate_system:
        overrides["output_bbox_coordinate_system"] = output_bbox_coordinate_system
    if bool(getattr(args, "sam3", False)):
        sam3_ep = str(getattr(args, "sam3_endpoint", "") or "").strip()
        if sam3_ep:
            overrides["sam3_endpoint"] = sam3_ep
    return overrides


def _make_override_settings(overrides: Mapping[str, Any] | None) -> runtime_config.Settings:
    updates = dict(overrides) if isinstance(overrides, Mapping) else {}
    return replace(runtime_config.settings, **updates)


@contextmanager
def _apply_runtime_overrides(overrides: Mapping[str, Any] | None) -> Iterator[runtime_config.Settings]:
    patched_settings = _make_override_settings(overrides)
    with ExitStack() as stack:
        stack.enter_context(patch.object(runtime_config, "settings", patched_settings))
        stack.enter_context(patch.object(image_argument_extraction_module, "settings", patched_settings))
        stack.enter_context(patch.object(sam3_grounding_module, "global_settings", patched_settings))
        stack.enter_context(patch.object(m2e2_adapter_module, "settings", patched_settings))
        stack.enter_context(patch.object(candidate_typing_module, "settings", patched_settings))
        yield patched_settings


def _compact_candidate_event_types(value: Any, limit: int = 5) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        return []
    summary: list[dict[str, Any]] = []
    for item in value:
        if not isinstance(item, Mapping):
            continue
        summary.append(
            {
                "label": str(item.get("label") or ""),
                "source": str(item.get("source") or ""),
                "score": round(float(item.get("score", 0.0) or 0.0), 4),
                "status": str(item.get("status") or ""),
                "support_count": len(item.get("support_ids", [])) if isinstance(item.get("support_ids"), list) else 0,
            }
        )
    summary.sort(key=lambda row: (-float(row["score"]), row["label"], row["source"]))
    return summary[:limit]


def _summarize_stage_decisions(final_state: Mapping[str, Any]) -> dict[str, Any]:
    decisions = final_state.get("stage_decisions")
    if not isinstance(decisions, Mapping):
        return {}
    summary: dict[str, Any] = {}
    for key in ("candidate_typing",):
        value = decisions.get(key)
        if isinstance(value, Mapping):
            summary[key] = dict(value)
    return summary


def _build_per_sample_metrics(
    *,
    sample_id: str | None,
    final_state: Mapping[str, Any],
) -> dict[str, Any]:
    stage_decisions_summary = _summarize_stage_decisions(final_state)
    return {
        "sample_id": sample_id,
        "selected_event_type": str(final_state.get("selected_event_type") or ""),
        "candidate_event_types_summary": _compact_candidate_event_types(final_state.get("candidate_event_types")),
        "stage_decisions_summary": stage_decisions_summary,
    }


def _empty_eval_aggregate(files: Mapping[str, Any], skipped_count: int = 0) -> dict[str, Any]:
    return {
        "count": 0,
        "skipped_count": int(skipped_count),
        "candidate_typing_fallback_count": 0,
        "files": dict(files),
    }


def _accumulate_metrics(summary: dict[str, Any], record: Mapping[str, Any]) -> None:
    summary["count"] += 1
    stage_decisions_summary = record.get("stage_decisions_summary")
    if isinstance(stage_decisions_summary, Mapping):
        candidate_typing = stage_decisions_summary.get("candidate_typing")
        if isinstance(candidate_typing, Mapping):
            if bool(candidate_typing.get("fallback")):
                summary["candidate_typing_fallback_count"] += 1
def _load_metric_records(path: str | Path) -> list[dict[str, Any]]:
    metric_path = Path(path)
    if not metric_path.exists():
        return []
    records: list[dict[str, Any]] = []
    for line in metric_path.read_text(encoding="utf-8").splitlines():
        payload = line.strip()
        if not payload:
            continue
        try:
            record = json.loads(payload)
        except json.JSONDecodeError:
            continue
        if isinstance(record, Mapping):
            records.append(dict(record))
    return records


def _build_summary_from_metric_records(
    *,
    metric_records: list[dict[str, Any]],
    files: Mapping[str, Any],
    skipped_count: int,
) -> dict[str, Any]:
    summary = _empty_eval_aggregate(files, skipped_count=skipped_count)
    for record in metric_records:
        _accumulate_metrics(summary, record)
    summary["skipped_count"] = int(skipped_count)
    summary["files"] = dict(files)
    return summary


def _write_evaluation_result_record(
    output_dir: str | Path,
    result: Mapping[str, Any],
    *,
    summary: Mapping[str, Any],
) -> None:
    files = initialize_output_paths(output_dir)
    prediction = result.get("prediction")
    append_jsonl_record(files["predictions"], prediction if isinstance(prediction, Mapping) else {})
    metrics = result.get("per_sample_metrics")
    append_jsonl_record(files["per_sample_metrics"], metrics if isinstance(metrics, Mapping) else {})
    safe_write_summary(files["summary"], summary)


def evaluate_sample(
    sample: dict[str, Any],
    image_root: str | Path,
    *,
    graph: Any,
    output_bbox_coordinate_system: str | None = None,
) -> dict[str, Any]:
    agent_input = m2e2_sample_to_agent_state(sample, image_root)
    final_state = graph.invoke(agent_input)
    gold = extract_m2e2_gold_record(sample)
    prediction = agent_output_to_m2e2_prediction(
        sample,
        final_state,     raw_image=agent_input.get("raw_image"),
        output_bbox_coordinate_system=output_bbox_coordinate_system,
    )
    sample_id = gold.get("sample_id")
    per_sample_metrics = _build_per_sample_metrics(
        sample_id=sample_id,
        final_state=final_state,
    )
    return {
        "sample_id": sample_id,
        "agent_input": agent_input,
        "gold": gold,
        "prediction": prediction,
        "per_sample_metrics": per_sample_metrics,
    }


def run_incremental_evaluation(
    samples: list[dict[str, Any]],
    image_root: str | Path,
    output_dir: str | Path,
    *,
    resume: bool = False,
    runtime_overrides: Mapping[str, Any] | None = None,
    output_bbox_coordinate_system: str | None = None,
) -> dict[str, Any]:
    files = initialize_output_paths(output_dir)
    processed_ids = read_existing_processed_ids(output_dir) if resume else set()
    metric_records = _load_metric_records(files["per_sample_metrics"]) if resume else []
    skipped_count = 0
    summary = _build_summary_from_metric_records(metric_records=metric_records, files=files, skipped_count=skipped_count)
    safe_write_summary(files["summary"], summary)

    with _apply_runtime_overrides(runtime_overrides):
        graph = build_graph()

        for sample in samples:
            sample_id = get_m2e2_sample_id(sample)
            if resume and sample_id and sample_id in processed_ids:
                skipped_count += 1
                summary = _build_summary_from_metric_records(
                    metric_records=metric_records,
                    files=files,
                    skipped_count=skipped_count,
                )
                safe_write_summary(files["summary"], summary)
                continue

            try:
                result = evaluate_sample(
                    sample,
                    image_root,
                    graph=graph,
                    output_bbox_coordinate_system=output_bbox_coordinate_system,
                )
            except Exception as exc:
                # A single malformed/no-event sample or transient backend
                # failure must not abort the whole shard.
                metric_record = {
                    "sample_id": sample_id,
                }
                metric_records.append(metric_record)
                append_jsonl_record(
                    files["errors"],
                    {"sample_id": sample_id, "skipped": True, "error": str(exc)},
                )
                append_jsonl_record(files["per_sample_metrics"], metric_record)
                processed_ids.add(sample_id)
                summary = _build_summary_from_metric_records(
                    metric_records=metric_records,
                    files=files,
                    skipped_count=skipped_count,
                )
                safe_write_summary(files["summary"], summary)
                continue
            metrics = result.get("per_sample_metrics")
            if isinstance(metrics, Mapping):
                metric_records.append(dict(metrics))
            summary = _build_summary_from_metric_records(
                metric_records=metric_records,
                files=files,
                skipped_count=skipped_count,
            )
            _write_evaluation_result_record(output_dir, result, summary=summary)
            if sample_id:
                processed_ids.add(sample_id)

    summary = _build_summary_from_metric_records(metric_records=metric_records, files=files, skipped_count=skipped_count)
    safe_write_summary(files["summary"], summary)
    return summary


def main() -> None:
    args = parse_args()
    samples = load_m2e2_samples(args.input)
    limited = samples[: max(0, int(args.limit))]
    summary = run_incremental_evaluation(
        limited,
        args.image_root,
        args.output_dir,
        resume=bool(args.resume),
        runtime_overrides=_build_runtime_overrides(args),
        output_bbox_coordinate_system=getattr(args, "output_bbox_coordinate_system", None),
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
