"""Core data schemas for the SAM3 skill-evolution pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field, field_validator

# ---------------------------------------------------------------------------
# Type aliases
# ---------------------------------------------------------------------------

EpisodeMode = Literal["role_only", "role_hint", "oracle_target"]
FailureType = Literal[
    "hit", "no_output", "wrong_object", "too_large", "too_small", "ambiguous", "missed"
]
PromptType = Literal[
    "visual_description", "relation_anchor", "collective", "spatial", "oracle"
]


# ---------------------------------------------------------------------------
# BBox
# ---------------------------------------------------------------------------

class BBox(BaseModel):
    """Axis-aligned bounding box in [x1, y1, x2, y2] pixel coordinates."""

    x1: float
    y1: float
    x2: float
    y2: float

    @classmethod
    def from_list(cls, coords: List[float]) -> "BBox":
        return cls(x1=coords[0], y1=coords[1], x2=coords[2], y2=coords[3])

    def to_list(self) -> List[float]:
        return [self.x1, self.y1, self.x2, self.y2]

    @property
    def area(self) -> float:
        return max(0.0, self.x2 - self.x1) * max(0.0, self.y2 - self.y1)

    @property
    def valid(self) -> bool:
        return self.x2 > self.x1 and self.y2 > self.y1

    @field_validator("x1", "y1", "x2", "y2", mode="before")
    @classmethod
    def _coerce_float(cls, v: Any) -> float:
        return float(v)


# ---------------------------------------------------------------------------
# Episode and PromptInput (no GT leakage)
# ---------------------------------------------------------------------------

class GroundingEpisode(BaseModel):
    """One image-action-role grounding episode.

    IMPORTANT: ``gt_bbox`` must never be passed to PromptAgent or SkillRetriever.
    Only Evaluator is allowed to read ``gt_bbox``.
    """

    episode_id: str
    image_id: str
    image_path: Path
    verb: str
    role: str
    noun: Optional[str] = None
    gt_bbox: Optional[BBox] = None   # evaluator-only single target box
    gt_bboxes: Optional[List[BBox]] = None  # evaluator-only multi-target boxes
    image_width: Optional[int] = None
    image_height: Optional[int] = None


class PromptInput(BaseModel):
    """What PromptAgent is allowed to see — no GT data of any kind."""

    episode_id: str
    image_id: str
    image_path: Path
    verb: str
    role: str
    text_hint: Optional[str] = None
    mode: EpisodeMode


# ---------------------------------------------------------------------------
# PromptAgent output
# ---------------------------------------------------------------------------

class PromptAction(BaseModel):
    prompt: str
    prompt_type: PromptType = "visual_description"
    target_count: int = 1
    rationale: str = ""
    retrieved_skill_ids: List[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# SAM3 output
# ---------------------------------------------------------------------------

class Sam3Detection(BaseModel):
    bbox: BBox
    score: float = 0.0
    class_name: str = ""

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Sam3Detection":
        raw_bbox = d.get("bbox", [])
        if isinstance(raw_bbox, list) and len(raw_bbox) == 4:
            bbox = BBox.from_list([float(c) for c in raw_bbox])
        else:
            bbox = BBox(x1=0, y1=0, x2=0, y2=0)
        return cls(
            bbox=bbox,
            score=float(d.get("score", 0.0)),
            class_name=str(d.get("class_name", "")),
        )


class Sam3Prediction(BaseModel):
    episode_id: str
    prompt: str
    detections: List[Sam3Detection] = Field(default_factory=list)
    selected_bbox: Optional[BBox] = None
    error: Optional[str] = None

# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

class EvalResult(BaseModel):
    episode_id: str
    image_id: str
    verb: str
    role: str
    gt_bbox: Optional[List[float]] = None
    pred_bbox: Optional[List[float]] = None
    iou: float
    hit: bool
    failure_type: FailureType
    n_detections: int
    n_gt: int = 1          # number of annotated target instances
    n_matched: int = 0     # GT instances matched by a pred at IoU >= threshold
    prompt: str = ""
    prompt_type: str = ""
    retrieved_skill_ids: List[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Skill store
# ---------------------------------------------------------------------------

class SkillSection(BaseModel):
    skill_id: str
    title: str
    body: str


# ---------------------------------------------------------------------------
# Episode log (JSONL record)
# ---------------------------------------------------------------------------

class EpisodeLog(BaseModel):
    episode_id: str
    image_id: str
    verb: str
    role: str
    mode: EpisodeMode
    text_hint: Optional[str] = None
    noun: Optional[str] = None
    gt_bbox: Optional[List[float]] = None
    prompt_action: Dict[str, Any] = Field(default_factory=dict)
    sam3_detections: List[Dict[str, Any]] = Field(default_factory=list)
    selected_bbox: Optional[List[float]] = None
    sam3_error: Optional[str] = None
    eval_result: Dict[str, Any] = Field(default_factory=dict)
