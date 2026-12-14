from __future__ import annotations

from dataclasses import dataclass, field, fields
import json
import math
from pathlib import Path
import numpy as np


@dataclass(frozen=True)
class Config:
    confidence_threshold: float = 0.3
    min_valid_joints: int = 8
    shelf_debounce_frames: int = 3
    near_waist: float = 0.65
    near_torso: float = 0.65
    near_head: float = 0.45
    direction_speed: float = 0.15
    approach_frames: int = 2
    min_approach: float = 0.15
    persistence_frames: int = 5
    persistence_seconds: float = 0.3
    state_timeout: float = 4.0
    cooldown_seconds: float = 3.0
    max_gap_seconds: float = 0.75
    person_ttl_seconds: float = 30.0
    history_frames: int = 30

    def __post_init__(self):
        for f in fields(self):
            value = getattr(self, f.name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{f.name} must be finite and positive")
            if isinstance(f.default, int) and not isinstance(value, int):
                raise ValueError(f"{f.name} must be an integer")
        if self.confidence_threshold > 1 or self.min_valid_joints > 17:
            raise ValueError("Invalid pose quality thresholds")
        if self.person_ttl_seconds <= self.max_gap_seconds:
            raise ValueError("person_ttl_seconds must exceed max_gap_seconds")

    @classmethod
    def load(cls, path=None):
        return cls(**json.loads(Path(path).read_text(encoding="utf-8"))) if path else cls()


@dataclass
class PoseResult:
    person_id: int
    frame_number: int | None
    timestamp: float
    bbox: np.ndarray | None
    keypoints: np.ndarray
    pose_valid: bool
    valid_joint_count: int


@dataclass
class MovementEvent:
    name: str
    person_id: int
    wrist: str
    frame_number: int | None
    timestamp: float
    shelf_id: str | None = None


@dataclass
class WristFeatures:
    available: bool = False
    waist_distance: float = math.nan
    torso_distance: float = math.nan
    head_distance: float = math.nan
    waist_distance_px: float = math.nan
    torso_distance_px: float = math.nan
    velocity: float = math.nan
    direction: tuple[float, float] = (math.nan, math.nan)
    displacement: float = math.nan
    waist_speed: float = math.nan
    torso_speed: float = math.nan
    recent_min_waist: float = math.nan
    recent_mean_waist: float = math.nan
    near_waist_frames: int = 0
    near_torso_frames: int = 0
    shelf_id: str | None = None
    shelf_observation: str = "UNAVAILABLE"
    shelf_stable: bool = False
    dwell_frames: int = 0
    dwell_seconds: float = 0.0
    recent_shelf: bool = False


@dataclass
class MovementResult:
    person_id: int
    frame_number: int | None
    timestamp: float
    pose_valid: bool
    body_scale: float
    waist_center: tuple[float, float]
    torso_center: tuple[float, float]
    head_reference: tuple[float, float]
    wrists: dict[str, WristFeatures]
    events: list[MovementEvent] = field(default_factory=list)


MovementFeatures = MovementResult


@dataclass
class TriggerResult:
    trigger: bool
    evidence_score: float
    states: dict[str, str]
    reasons: list[str]
    wrists_triggered: list[str]
    score_type: str = "rule_based"
    condition_evidence: dict = field(default_factory=dict)
    trajectory_reasons: list[str] = field(default_factory=list)
    trajectory_evidence_score: float = 0.0


@dataclass
class PipelineResult:
    pose: PoseResult
    movement: MovementResult
    trigger: TriggerResult
