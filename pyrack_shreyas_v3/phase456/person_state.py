from dataclasses import dataclass, field
from .pose_history import PoseHistory


@dataclass
class ShelfState:
    current: str | None = None
    candidate: str | None = None
    candidate_frames: int = 0
    dwell_frames: int = 0
    entered_at: float | None = None
    last_interaction: float | None = None


@dataclass
class WristState:
    shelf: ShelfState = field(default_factory=ShelfState)
    stage: str = "IDLE"
    started_at: float | None = None
    cooldown_until: float = 0.0
    exit_waist: float = float("nan")
    exit_torso: float = float("nan")
    approach_waist: int = 0
    approach_torso: int = 0
    target: str | None = None
    near_frames: int = 0
    near_since: float | None = None
    near_waist_frames: int = 0
    near_torso_frames: int = 0
    source_shelf: str | None = None

    def reset_trigger(self):
        cooldown = self.cooldown_until
        shelf = self.shelf
        fresh = WristState()
        self.__dict__.update(fresh.__dict__)
        self.cooldown_until = cooldown
        self.shelf = shelf

    def reset(self):
        self.reset_trigger()
        self.shelf = ShelfState()


class PersonState:
    def __init__(self, history_frames):
        self.history = PoseHistory(history_frames)
        self.wrists = {side: WristState() for side in ("left", "right")}
        self.last_timestamp = None
        # Independent of trajectory resets/cooldown: four OR conditions per wrist.
        self.condition_evidence = {"left": {}, "right": {}}

    def reset(self):
        self.condition_evidence = {"left": {}, "right": {}}
        self.history.poses.clear()
        for side, wrist in self.wrists.items():
            wrist.reset()
            self.history.clear_wrist(side)
