"""Evaluate SAM3 predictions against grounding data ground-truth bounding boxes.

Provides:
  - box_iou           — standard IoU between two BBox objects
  - pred_inside_gt    — containment check (pred contained in gt)
  - best_box          — select the detection that best matches GT
  - classify_failure  — assign a FailureType to an episode
  - evaluate_episode  — produce a full EvalResult
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from .schemas import (
    BBox,
    EvalResult,
    FailureType,
    PromptAction,
    Sam3Prediction,
    GroundingEpisode,
)

if TYPE_CHECKING:
    pass

logger = logging.getLogger(__name__)

# Thresholds
HIT_IOU_THRESHOLD: float = 0.5
TOO_LARGE_RATIO: float = 3.0    # pred_area / gt_area > this → too_large
TOO_SMALL_RATIO: float = 0.15   # pred_area / gt_area < this → too_small
AMBIGUOUS_IOU_GAP: float = 0.1  # gap between top-2 scores < this → ambiguous


def box_iou(a: BBox, b: BBox) -> float:
    """Intersection over Union for two BBox objects."""
    ix1 = max(a.x1, b.x1)
    iy1 = max(a.y1, b.y1)
    ix2 = min(a.x2, b.x2)
    iy2 = min(a.y2, b.y2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter == 0.0:
        return 0.0
    union = a.area + b.area - inter
    return inter / union if union > 0.0 else 0.0


def pred_inside_gt(pred: BBox, gt: BBox, threshold: float = 0.8) -> bool:
    """Return True if pred is substantially contained within gt.

    Useful for detecting cases where SAM3 returns a sub-region of the GT box.
    """
    ix1 = max(pred.x1, gt.x1)
    iy1 = max(pred.y1, gt.y1)
    ix2 = min(pred.x2, gt.x2)
    iy2 = min(pred.y2, gt.y2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    return pred.area > 0 and (inter / pred.area) >= threshold


def best_box(
    prediction: Sam3Prediction,
    gt_bbox: BBox,
    iou_threshold: float = HIT_IOU_THRESHOLD,
) -> tuple[BBox | None, float]:
    """Select the detection with the highest IoU against gt_bbox.

    Returns (best_bbox, best_iou). Returns (None, 0.0) if no detections.
    """
    if not prediction.detections:
        return None, 0.0

    best: BBox | None = None
    best_iou = 0.0
    for det in prediction.detections:
        iou = box_iou(det.bbox, gt_bbox)
        if iou > best_iou:
            best_iou = iou
            best = det.bbox
    return best, best_iou


def match_multi(
    gt_bboxes: list[BBox],
    prediction: Sam3Prediction,
    iou_threshold: float = HIT_IOU_THRESHOLD,
) -> tuple[int, list[float], list[BBox | None]]:
    """Maximum-bipartite 1-to-1 match of GT boxes against SAM3 detections.

    An edge (pred, gt) exists iff IoU(pred, gt) >= iou_threshold. We then take the
    MAXIMUM-cardinality matching (Kuhn's augmenting paths) so the score is the
    largest number of GT instances that can be simultaneously covered, each by a
    distinct detection — n_matched of N targets gives partial credit (k of n). This
    mirrors the production scorer's max-matching, not greedy
    per-GT assignment which can under-count when choices conflict.

    Returns (n_matched, per_gt_best_iou, per_gt_matched_box).
    """
    preds = list(prediction.detections)
    n_gt = len(gt_bboxes)
    n_pred = len(preds)

    # IoU matrix + adjacency (pred -> target with IoU >= threshold).
    iou_mat = [[box_iou(preds[p].bbox, gt_bboxes[g]) for g in range(n_gt)]
               for p in range(n_pred)]
    adj = [[g for g in range(n_gt) if iou_mat[p][g] >= iou_threshold]
           for p in range(n_pred)]

    # Kuhn's algorithm: match_gt[g] = pred index assigned to target g, or -1.
    match_gt = [-1] * n_gt

    def _augment(p: int, visited: list[bool]) -> bool:
        for g in adj[p]:
            if not visited[g]:
                visited[g] = True
                if match_gt[g] == -1 or _augment(match_gt[g], visited):
                    match_gt[g] = p
                    return True
        return False

    for p in range(n_pred):
        _augment(p, [False] * n_gt)

    n_matched = sum(1 for p in match_gt if p != -1)
    # per-GT best IoU over ALL preds (for mean_iou logging, independent of match);
    # per-GT matched box = the detection assigned by the maximum matching.
    per_iou = [max((iou_mat[p][g] for p in range(n_pred)), default=0.0)
               for g in range(n_gt)]
    per_box = [preds[match_gt[g]].bbox if match_gt[g] != -1 else None
               for g in range(n_gt)]

    return n_matched, per_iou, per_box


def classify_failure(
    pred_bbox: BBox | None,
    gt_bbox: BBox | None,
    best_iou: float,
    n_detections: int,
    prediction: Sam3Prediction,
    iou_threshold: float = HIT_IOU_THRESHOLD,
) -> FailureType:
    """Classify the failure mode for an episode.

    Decision tree:
    1. hit             — IoU >= threshold
    2. no_output       — zero detections
    3. missed          — detections exist but none within a loose IoU range (0.1)
    4. too_large       — pred area >> gt area
    5. too_small       — pred area << gt area
    6. ambiguous       — top-2 IoU scores are close, wrong one selected
    7. wrong_object    — catch-all low IoU
    """
    if best_iou >= iou_threshold:
        return "hit"

    if n_detections == 0:
        return "no_output"

    if gt_bbox is None:
        return "wrong_object"

    # Size-based checks before missed: a box that swallows GT is too_large, not missed.
    if pred_bbox is not None and gt_bbox.area > 0:
        ratio = pred_bbox.area / gt_bbox.area
        if ratio > TOO_LARGE_RATIO:
            return "too_large"
        if ratio < TOO_SMALL_RATIO:
            return "too_small"

    if best_iou < 0.1:
        return "missed"

    # Check if the gap between the top-2 detections' IoU against GT is small
    if gt_bbox is not None and len(prediction.detections) >= 2:
        ious = sorted(
            [box_iou(d.bbox, gt_bbox) for d in prediction.detections],
            reverse=True,
        )
        if ious[0] - ious[1] < AMBIGUOUS_IOU_GAP:
            return "ambiguous"

    return "wrong_object"


def evaluate_episode(
    episode: GroundingEpisode,
    prediction: Sam3Prediction,
    action: PromptAction,
    iou_threshold: float = HIT_IOU_THRESHOLD,
) -> EvalResult:
    """Produce a full EvalResult for one episode.

    Args:
        episode:        The full GroundingEpisode including gt_bbox.
        prediction:     SAM3 output for this episode.
        action:         The PromptAction that generated the SAM3 query.
        iou_threshold:  IoU threshold for a hit.
    """
    n_det = len(prediction.detections)

    # Multi-instance evaluation (same-role objects): match every GT box
    # against detections; score by per-GT recall. Covers both collective
    # (n_gt=1) and individual (n_gt=N) cases uniformly.
    if episode.gt_bboxes:
        gt_list = episode.gt_bboxes
        n_gt = len(gt_list)
        n_matched, per_iou, per_box = match_multi(gt_list, prediction, iou_threshold)
        mean_iou = round(sum(per_iou) / n_gt, 4) if n_gt else 0.0
        hit = (n_gt > 0 and n_matched == n_gt)  # episode "hit" = all instances found
        first_box = next((b for b in per_box if b is not None), None)
        failure = "no_output" if n_det == 0 else ("hit" if hit else "missed")
        return EvalResult(
            episode_id=episode.episode_id,
            image_id=episode.image_id,
            verb=episode.verb,
            role=episode.role,
            gt_bbox=gt_list[0].to_list(),
            pred_bbox=first_box.to_list() if first_box else None,
            iou=mean_iou,
            hit=hit,
            failure_type=failure,
            n_detections=n_det,
            n_gt=n_gt,
            n_matched=n_matched,
            prompt=action.prompt,
            prompt_type=action.prompt_type,
            retrieved_skill_ids=action.retrieved_skill_ids,
        )

    gt_bbox = episode.gt_bbox

    if gt_bbox is None:
        # No GT annotation — skip scoring
        return EvalResult(
            episode_id=episode.episode_id,
            image_id=episode.image_id,
            verb=episode.verb,
            role=episode.role,
            gt_bbox=None,
            pred_bbox=None,
            iou=0.0,
            hit=False,
            failure_type="missed",
            n_detections=n_det,
            n_gt=0,
            n_matched=0,
            prompt=action.prompt,
            prompt_type=action.prompt_type,
            retrieved_skill_ids=action.retrieved_skill_ids,
        )

    pred_bbox_obj, iou = best_box(prediction, gt_bbox, iou_threshold)
    failure = classify_failure(
        pred_bbox_obj, gt_bbox, iou, n_det, prediction, iou_threshold
    )

    return EvalResult(
        episode_id=episode.episode_id,
        image_id=episode.image_id,
        verb=episode.verb,
        role=episode.role,
        gt_bbox=gt_bbox.to_list(),
        pred_bbox=pred_bbox_obj.to_list() if pred_bbox_obj else None,
        iou=round(iou, 4),
        hit=(failure == "hit"),
        failure_type=failure,
        n_detections=n_det,
        n_gt=1,
        n_matched=1 if failure == "hit" else 0,
        prompt=action.prompt,
        prompt_type=action.prompt_type,
        retrieved_skill_ids=action.retrieved_skill_ids,
    )


def aggregate_results(results: list[EvalResult]) -> dict:
    """Compute aggregate metrics from a list of EvalResults."""
    if not results:
        return {}

    n = len(results)
    # Per-GT recall: total matched instances / total GT instances.
    # For single-target records this equals the episode hit rate; multi-instance
    # multi-instance it correctly counts each object.
    total_gt = sum(r.n_gt for r in results)
    total_matched = sum(r.n_matched for r in results)
    hit_rate = round(total_matched / total_gt, 4) if total_gt else 0.0
    mean_iou = sum(r.iou for r in results) / n

    by_role: dict[str, dict] = {}
    for r in results:
        entry = by_role.setdefault(
            r.role, {"n_ep": 0, "n_gt": 0, "n_hit": 0, "iou_sum": 0.0}
        )
        entry["n_ep"] += 1
        entry["n_gt"] += r.n_gt
        entry["n_hit"] += r.n_matched
        entry["iou_sum"] += r.iou

    by_failure: dict[str, int] = {}
    for r in results:
        by_failure[r.failure_type] = by_failure.get(r.failure_type, 0) + 1

    return {
        "n_episodes": n,
        "n_gt": total_gt,
        "n_hit": total_matched,
        "hit_rate": hit_rate,
        "mean_iou": round(mean_iou, 4),
        "by_role": {
            role: {
                "n": v["n_gt"],          # GT instances for this role
                "n_hit": v["n_hit"],     # matched instances
                "hit_rate": round(v["n_hit"] / v["n_gt"], 4) if v["n_gt"] else 0.0,
                "mean_iou": round(v["iou_sum"] / v["n_ep"], 4) if v["n_ep"] else 0.0,
            }
            for role, v in sorted(by_role.items())
        },
        "by_failure_type": dict(
            sorted(by_failure.items(), key=lambda x: -x[1])
        ),
    }
