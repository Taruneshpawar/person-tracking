"""Strict shelf-to-body trajectory trigger, never an ML probability."""
import math
from .types import TriggerResult


SCORES = {"IDLE": 0.0, "HAND_IN_SHELF": 0.25, "HAND_EXITED_SHELF": 0.5,
          "MOVING_TO_BODY": 0.75, "NEAR_WAIST_OR_TORSO": 0.9, "TRIGGERED": 1.0}


class Phase6Trigger:
    def __init__(self, config):
        self.config = config

    def process(self, movement, state):
        # A wrist near a body part is normal in many actions.  The only final
        # trigger is the ordered trajectory in _trajectory(): calibrated shelf
        # entry, confirmed exit, movement toward a body target, then sustained
        # proximity.  No shelf interaction means no concealment proposal.
        return self._trajectory(movement, state)

    def _trajectory(self, movement, state):
        cfg = self.config
        now = movement.timestamp
        triggered, reasons = [], []
        for side, f in movement.wrists.items():
            ws = state.wrists[side]
            if (not movement.pose_valid or not f.available
                    or not math.isfinite(f.waist_distance)
                    or not math.isfinite(f.torso_distance)):
                ws.reset_trigger()
                continue
            if now < ws.cooldown_until:
                continue
            if ws.stage == "TRIGGERED":
                ws.reset_trigger()
            if ws.started_at is not None and now - ws.started_at > cfg.state_timeout:
                ws.reset_trigger()
            events = [e for e in movement.events if e.wrist == side]
            for event in events:
                if event.name.endswith("ENTERED_SHELF"):
                    ws.reset_trigger()
                    ws.stage, ws.started_at = "HAND_IN_SHELF", now
                    ws.source_shelf = event.shelf_id
                elif event.name.endswith("EXITED_SHELF") and ws.stage == "HAND_IN_SHELF":
                    if event.shelf_id == ws.source_shelf:
                        ws.stage = "HAND_EXITED_SHELF"
                        ws.exit_waist, ws.exit_torso = f.waist_distance, f.torso_distance
            if ws.stage not in ("HAND_EXITED_SHELF", "MOVING_TO_BODY", "NEAR_WAIST_OR_TORSO"):
                continue
            # An observed shelf return suspends body persistence immediately,
            # even before the shelf-entry debounce completes.
            if not f.shelf_stable or f.shelf_observation != "OUTSIDE":
                ws.near_frames, ws.near_since = 0, None
                ws.approach_waist = ws.approach_torso = 0
                continue
            if f.head_distance <= cfg.near_head:
                ws.reset_trigger()
                continue
            if ws.stage == "HAND_EXITED_SHELF":
                for target in ("waist", "torso"):
                    speed = getattr(f, target + "_speed")
                    attr = "approach_" + target
                    setattr(ws, attr, getattr(ws, attr) + 1 if speed < -cfg.direction_speed else 0)
                    distance = getattr(f, target + "_distance")
                    net = getattr(ws, "exit_" + target) - distance
                    if getattr(ws, attr) >= cfg.approach_frames and math.isfinite(net) and net >= cfg.min_approach:
                        ws.stage, ws.target = "MOVING_TO_BODY", target
                        break
            if ws.stage in ("MOVING_TO_BODY", "NEAR_WAIST_OR_TORSO"):
                if ws.target not in ("waist", "torso"):
                    ws.reset_trigger()
                    continue
                distance = getattr(f, ws.target + "_distance")
                if distance <= getattr(cfg, "near_" + ws.target):
                    ws.stage = "NEAR_WAIST_OR_TORSO"
                    if ws.near_since is None:
                        ws.near_since = now
                    ws.near_frames += 1
                    if ws.near_frames >= cfg.persistence_frames and now - ws.near_since >= cfg.persistence_seconds:
                        ws.stage = "TRIGGERED"
                        ws.cooldown_until = now + cfg.cooldown_seconds
                        triggered.append(side)
                        reasons.append(f"{side}: {ws.source_shelf} -> {ws.target}; debounced entry/exit, approach, sustained proximity")
                else:
                    ws.stage = "MOVING_TO_BODY"
                    ws.near_frames, ws.near_since = 0, None
        states = {side: ws.stage for side, ws in state.wrists.items()}
        if not reasons:
            reasons = [f"{side}: {ws.stage}; shelf={ws.source_shelf}; target={ws.target}"
                       for side, ws in state.wrists.items() if ws.stage != "IDLE"]
        return TriggerResult(bool(triggered), max(SCORES[s] for s in states.values()),
                             states, reasons, triggered)
