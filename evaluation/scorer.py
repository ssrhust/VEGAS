from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
import sys
from typing import Any, Iterable, Mapping

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from vegas_agent.ontology import get_supported_event_types

_EVENT_TYPE_EXPLICIT_ALIASES = {
    "Justice:ArrestJail": "Justice:Arrest-Jail",
    "Contact:PhoneWrite": "Contact:Phone-Write",
    "Transaction:TransferMoney": "Transaction:Transfer-Money",
    "Arrest": "Justice:Arrest-Jail",
    "Writing": "Contact:Phone-Write",
}

_ROLE_EXPLICIT_ALIASES = {
    "Detainee": "Person",
    "Suspect": "Person",
}

def canonicalize_event_type(value: Any) -> str:
    raw = str(value or "").strip()
    if not raw:
        return ""
    if raw in _EVENT_TYPE_EXPLICIT_ALIASES:
        return _EVENT_TYPE_EXPLICIT_ALIASES[raw]
    supported = get_supported_event_types()
    if raw in supported:
        return raw

    normalized_key = _normalize_key(raw)
    canonical_lookup = {_normalize_key(event_type): event_type for event_type in supported}
    canonical_lookup.update(
        {_normalize_key(alias): target for alias, target in _EVENT_TYPE_EXPLICIT_ALIASES.items()}
    )
    return canonical_lookup.get(normalized_key, raw)

def canonicalize_role(value: Any) -> str:
    raw = str(value or "").strip()
    if not raw:
        return ""
    normalized_key = _normalize_key(raw)
    if raw in _ROLE_EXPLICIT_ALIASES:
        return _ROLE_EXPLICIT_ALIASES[raw]
    normalized_aliases = {
        _normalize_key(alias): target for alias, target in _ROLE_EXPLICIT_ALIASES.items()
    }
    if normalized_key in normalized_aliases:
        return normalized_aliases[normalized_key]
    return raw

def load_json_or_jsonl(path: str | Path) -> list[dict[str, Any]]:
    input_path = Path(path)
    text = input_path.read_text(encoding="utf-8")
    if input_path.suffix.lower() == ".jsonl":
        records: list[dict[str, Any]] = []
        for line in text.splitlines():
            payload = line.strip()
            if not payload:
                continue
            data = json.loads(payload)
            if isinstance(data, dict):
                records.append(data)
        return records

    data = json.loads(text)
    if isinstance(data, list):
        return [item for item in data if isinstance(item, dict)]
    if isinstance(data, dict):
        for key in ("samples", "data", "items"):
            value = data.get(key)
            if isinstance(value, list):
                return [item for item in value if isinstance(item, dict)]
        return [data]
    raise ValueError(f"Unsupported JSON payload in {input_path}")

def index_predictions_by_id(records: Iterable[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    indexed: dict[str, dict[str, Any]] = {}
    for record in records:
        sample_id = str(record.get("id") or "").strip()
        if not sample_id:
            continue
        indexed[sample_id] = dict(record)
    return indexed

def load_sample_id_filter(
    sample_ids: list[str] | None,
    sample_ids_file: str | None,
) -> set[str]:
    ids: set[str] = set()
    for sample_id in sample_ids or []:
        normalized = str(sample_id).strip()
        if normalized:
            ids.add(normalized)

    if sample_ids_file:
        for line in Path(sample_ids_file).read_text(encoding="utf-8").splitlines():
            normalized = line.strip()
            if normalized:
                ids.add(normalized)
    return ids

def filter_gold_samples_for_scope(
    gold_samples: list[dict[str, Any]],
    predictions_by_id: Mapping[str, Mapping[str, Any]],
    score_scope: str,
    sample_id_filter: set[str] | None,
) -> list[dict[str, Any]]:
    if score_scope not in {"all", "predicted", "sample_ids"}:
        raise ValueError(f"Unsupported score scope: {score_scope}")

    gold_ids = [str(sample.get("id") or "").strip() for sample in gold_samples]
    if score_scope == "all":
        filtered_gold_samples = gold_samples
    elif score_scope == "predicted":
        filtered_gold_samples = [
            sample
            for sample, sample_id in zip(gold_samples, gold_ids)
            if sample_id and sample_id in predictions_by_id
        ]
    else:
        if not sample_id_filter:
            raise ValueError("--score-scope=sample_ids requires --sample-ids or --sample-ids-file")
        filtered_gold_samples = [
            sample
            for sample, sample_id in zip(gold_samples, gold_ids)
            if sample_id and sample_id in sample_id_filter
        ]
    return filtered_gold_samples

def resolve_gold_event_type(sample: Mapping[str, Any]) -> str:
    meta = sample.get("meta")
    if isinstance(meta, Mapping):
        event_type = canonicalize_event_type(meta.get("crossmedia_event_type"))
        if event_type:
            return event_type
    event_type = canonicalize_event_type(sample.get("event_type"))
    if event_type:
        return event_type
    mentions = sample.get("text_event_mentions")
    if isinstance(mentions, list):
        for mention in mentions:
            if isinstance(mention, Mapping):
                event_type = canonicalize_event_type(mention.get("event_type"))
                if event_type:
                    return event_type
    image_event = sample.get("image_event")
    if isinstance(image_event, Mapping):
        event_type = canonicalize_event_type(image_event.get("event_type"))
        if event_type:
            return event_type
    return ""

def resolve_predicted_event_type(record: Mapping[str, Any] | None) -> str:
    if not isinstance(record, Mapping):
        return ""
    prediction = record.get("prediction")
    if isinstance(prediction, Mapping):
        return canonicalize_event_type(prediction.get("event_type"))
    return canonicalize_event_type(record.get("event_type"))

def extract_gold_text_argument_tuples(
    sample: Mapping[str, Any],
) -> list[tuple[Any, ...]]:
    tuples: list[tuple[Any, ...]] = []
    mentions = sample.get("text_event_mentions")
    if not isinstance(mentions, list):
        return tuples
    for mention in mentions:
        if not isinstance(mention, Mapping):
            continue
        event_type = canonicalize_event_type(mention.get("event_type") or resolve_gold_event_type(sample))
        arguments = mention.get("arguments")
        if not isinstance(arguments, list):
            continue
        for argument in arguments:
            if not isinstance(argument, Mapping):
                continue
            role = canonicalize_role(argument.get("role"))
            start = argument.get("start")
            end = argument.get("end")
            if not role or not isinstance(start, int) or not isinstance(end, int):
                continue
            tuples.append((event_type, role, start, end))
    return tuples

def extract_predicted_text_argument_tuples(
    record: Mapping[str, Any] | None,
) -> list[tuple[Any, ...]]:
    if not isinstance(record, Mapping):
        return []
    prediction = record.get("prediction")
    if not isinstance(prediction, Mapping):
        prediction = record
    event_type = canonicalize_event_type(prediction.get("event_type"))
    arguments = prediction.get("text_arguments")
    if not isinstance(arguments, list):
        return []
    tuples: list[tuple[Any, ...]] = []
    for argument in arguments:
        if not isinstance(argument, Mapping):
            continue
        role = canonicalize_role(argument.get("role"))
        start = argument.get("start")
        end = argument.get("end")
        if not role or not isinstance(start, int) or not isinstance(end, int):
            continue
        tuples.append((event_type, role, start, end))
    return tuples

def extract_gold_image_arguments(sample: Mapping[str, Any]) -> list[dict[str, Any]]:
    arguments = sample.get("image_arguments_flat")
    extracted: list[dict[str, Any]] = []
    if isinstance(arguments, list):
        for argument in arguments:
            normalized = _normalize_gold_image_argument(argument)
            if normalized is not None:
                extracted.append(normalized)
        if extracted:
            return extracted

    image_event = sample.get("image_event")
    if not isinstance(image_event, Mapping):
        return []
    event_type = canonicalize_event_type(image_event.get("event_type") or resolve_gold_event_type(sample))
    role_map = image_event.get("role")
    if not isinstance(role_map, Mapping):
        return []
    for role, boxes in role_map.items():
        if not isinstance(boxes, list):
            continue
        for item in boxes:
            if not isinstance(item, Mapping):
                continue
            bbox = normalize_bbox(item.get("bbox"))
            if bbox is None:
                continue
            extracted.append(
                {
                    "event_type": event_type,
                    "role": canonicalize_role(role),
                    "bbox": bbox,
                }
            )
    return extracted

def extract_predicted_image_arguments(record: Mapping[str, Any] | None) -> list[dict[str, Any]]:
    if not isinstance(record, Mapping):
        return []
    prediction = record.get("prediction")
    if not isinstance(prediction, Mapping):
        prediction = record
    event_type = canonicalize_event_type(prediction.get("event_type"))
    arguments = prediction.get("image_arguments")
    if not isinstance(arguments, list):
        return []
    extracted: list[dict[str, Any]] = []
    for argument in arguments:
        if not isinstance(argument, Mapping):
            continue
        role = canonicalize_role(argument.get("role"))
        bbox = normalize_bbox(argument.get("bbox"))
        if not role or bbox is None:
            continue
        extracted.append(
            {
                "event_type": event_type,
                "role": role,
                "bbox": bbox,
            }
        )
    return extracted

def normalize_bbox(bbox: Any) -> list[float] | None:
    if not isinstance(bbox, list) or len(bbox) != 4:
        return None
    normalized: list[float] = []
    for value in bbox:
        try:
            normalized.append(float(value))
        except (TypeError, ValueError):
            return None
    return normalized

def bbox_iou(first: list[float], second: list[float]) -> float:
    left = max(first[0], second[0])
    top = max(first[1], second[1])
    right = min(first[2], second[2])
    bottom = min(first[3], second[3])
    if right <= left or bottom <= top:
        return 0.0
    intersection = (right - left) * (bottom - top)
    first_area = max(0.0, first[2] - first[0]) * max(0.0, first[3] - first[1])
    second_area = max(0.0, second[2] - second[0]) * max(0.0, second[3] - second[1])
    union = first_area + second_area - intersection
    if union <= 0.0:
        return 0.0
    return intersection / union

def _max_bipartite_matching_result(adj: list[list[int]], n_gold: int) -> list[int]:
    """Maximum bipartite matching via augmenting paths (DFS).

    Returns match_gold where match_gold[j] = pred index matched to gold j, or -1.
    """
    match_gold = [-1] * n_gold

    def augment(p: int, visited: list[bool]) -> bool:
        for g in adj[p]:
            if not visited[g]:
                visited[g] = True
                if match_gold[g] == -1 or augment(match_gold[g], visited):
                    match_gold[g] = p
                    return True
        return False

    for p in range(len(adj)):
        augment(p, [False] * n_gold)
    return match_gold

def match_image_arguments_max_matching(
    predicted: list[dict[str, Any]],
    gold: list[dict[str, Any]],
    *,
    image_iou: float = 0.5,
) -> tuple[int, int, int]:
    """Max bipartite matching per (event_type, role) with IoU >= image_iou."""
    n_pred = len(predicted)
    n_gold = len(gold)

    pred_by_role: dict[tuple[str, str], list[int]] = {}
    for i, p in enumerate(predicted):
        pred_by_role.setdefault((p["event_type"], p["role"]), []).append(i)

    gold_by_role: dict[tuple[str, str], list[int]] = {}
    for j, g in enumerate(gold):
        gold_by_role.setdefault((g["event_type"], g["role"]), []).append(j)

    tp = 0
    for key, p_indices in pred_by_role.items():
        g_indices = gold_by_role.get(key, [])
        if not g_indices:
            continue

        pred_boxes = [predicted[i]["bbox"] for i in p_indices]
        gold_boxes = [gold[j]["bbox"] for j in g_indices]
        N_pred_role = len(p_indices)
        N_gold_role = len(g_indices)

        adj: list[list[int]] = []
        for lp in range(N_pred_role):
            neighbors: list[int] = []
            for lg in range(N_gold_role):
                iou = bbox_iou(pred_boxes[lp], gold_boxes[lg])
                if iou >= image_iou:
                    neighbors.append(lg)
            adj.append(neighbors)

        match_gold = _max_bipartite_matching_result(adj, N_gold_role)
        tp += sum(1 for m in match_gold if m != -1)

    return tp, n_pred, n_gold


def _prf(tp: int, fp: int, fn: int) -> dict[str, Any]:
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    f = 2 * p * r / (p + r) if (p + r) else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": round(p, 4), "recall": round(r, 4), "f1": round(f, 4)}


def score_predictions(
    gold_samples: list[dict[str, Any]],
    prediction_records: list[dict[str, Any]],
    *,
    image_iou: float = 0.5,
    score_scope: str = "all",
    sample_id_filter: set[str] | None = None,
) -> dict[str, Any]:
    """Score predictions against gold. Max-bipartite IoU>=image_iou for images."""
    predictions_by_id = index_predictions_by_id(prediction_records)
    gold_samples = filter_gold_samples_for_scope(
        gold_samples, predictions_by_id, score_scope, sample_id_filter,
    )

    # Arguments count only when the event type matches.
    g_text_tp = g_text_pred = g_text_gold = 0
    g_image_tp = g_image_pred = g_image_gold = 0
    for sample in gold_samples:
        sample_id = str(sample.get("id") or "").strip()
        gold_et = resolve_gold_event_type(sample)
        rec = predictions_by_id.get(sample_id)
        pred_et = resolve_predicted_event_type(rec)

        gold_text = extract_gold_text_argument_tuples(sample)
        pred_text = extract_predicted_text_argument_tuples(rec)
        gold_text_ctr = Counter(gold_text)
        pred_text_ctr = Counter(pred_text)
        s_text_tp = sum((gold_text_ctr & pred_text_ctr).values())

        gold_img = extract_gold_image_arguments(sample)
        pred_img = extract_predicted_image_arguments(rec)
        s_img_tp, s_img_pred, s_img_gold = match_image_arguments_max_matching(
            pred_img, gold_img, image_iou=image_iou,
        )
        if gold_et and pred_et == gold_et:
            g_text_tp += s_text_tp
            g_text_pred += sum(pred_text_ctr.values())
            g_text_gold += sum(gold_text_ctr.values())
            g_image_tp += s_img_tp
            g_image_pred += s_img_pred
            g_image_gold += s_img_gold

    return {
        "text_argument": _prf(g_text_tp, g_text_pred - g_text_tp, g_text_gold - g_text_tp),
        "image_argument": _prf(g_image_tp, g_image_pred - g_image_tp, g_image_gold - g_image_tp),
        "overall_argument": _prf(g_text_tp + g_image_tp,
                                      (g_text_pred + g_image_pred) - (g_text_tp + g_image_tp),
                                      (g_text_gold + g_image_gold) - (g_text_tp + g_image_tp)),
    }


def _normalize_gold_image_argument(argument: Any) -> dict[str, Any] | None:
    if not isinstance(argument, Mapping):
        return None
    event_type = canonicalize_event_type(argument.get("event_type"))
    role = canonicalize_role(argument.get("role"))
    bbox = normalize_bbox(argument.get("bbox"))
    if not event_type or not role or bbox is None:
        return None
    return {"event_type": event_type, "role": role, "bbox": bbox}


def _normalize_key(value: str) -> str:
    return "".join(ch for ch in value.lower() if ch.isalnum())
