import math
import time
from .types import Config, PipelineResult
from .phase4_pose import Phase4Pose
from .phase5_movement import Phase5Movement
from .phase6_trigger import Phase6Trigger
from .person_state import PersonState
from .shelf_zones import ShelfZones


class Phase456Pipeline:
    def __init__(self, estimator=None, config=None, shelves=None):
        self.config = config or Config()
        self.shelves = shelves or ShelfZones()
        self.phase4 = Phase4Pose(estimator, self.config)
        self.phase5 = Phase5Movement(self.config, self.shelves)
        self.phase6 = Phase6Trigger(self.config)
        self.states = {}

    def reset_person(self, person_id):
        self.states.pop(person_id, None)

    def reset_shelf_evidence(self):
        """A new outline cannot count as a wrist crossing the old outline."""
        for state in self.states.values():
            for wrist in state.wrists.values():
                wrist.reset()

    def expire(self, timestamp):
        for person_id, state in list(self.states.items()):
            if state.last_timestamp is not None and timestamp - state.last_timestamp > self.config.person_ttl_seconds:
                del self.states[person_id]

    def process(self, frame, person_id, bbox, frame_number=None, timestamp=None):
        timestamp = time.monotonic() if timestamp is None else timestamp
        self.shelves.validate_frame(frame)
        pose = self.phase4.process(frame, person_id, bbox, frame_number, timestamp)
        return self.process_pose(pose)

    def process_pose(self, pose):
        """Use a known full-frame PoseResult, including an invalid pose on loss."""
        if not math.isfinite(pose.timestamp):
            raise ValueError("timestamp must be finite seconds")
        self.expire(pose.timestamp)
        state = self.states.setdefault(pose.person_id, PersonState(self.config.history_frames))
        if state.last_timestamp is not None:
            dt = pose.timestamp - state.last_timestamp
            if dt <= 0:
                raise ValueError("Timestamps must strictly increase per person")
            if dt > self.config.max_gap_seconds:
                state.reset()
        state.last_timestamp = pose.timestamp
        movement = self.phase5.process(pose, state)
        trigger = self.phase6.process(movement, state)
        return PipelineResult(pose, movement, trigger)
