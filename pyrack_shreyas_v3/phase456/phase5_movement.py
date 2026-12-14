import math
import numpy as np
from scripts.normalize_pose_sequences import midpoint
from .pose_history import WristSample
from .types import MovementEvent, MovementResult, WristFeatures


def body_references(points):
    def pair(indices):
        return midpoint(points, indices) if np.isfinite(points[list(indices), :2]).all() else np.full(2, np.nan)
    waist = pair((11, 12))
    shoulders = pair((5, 6))
    torso = (waist + shoulders) / 2
    head_points = points[:5, :2]
    valid_head = head_points[np.isfinite(head_points).all(axis=1)]
    head = valid_head.mean(axis=0) if len(valid_head) else np.full(2, np.nan)
    scale = float(np.linalg.norm(shoulders - waist))
    if not math.isfinite(scale) or scale < 1:
        for pair_ids in ((5, 6), (11, 12)):
            candidate = float(np.linalg.norm(points[pair_ids[0], :2] - points[pair_ids[1], :2]))
            if math.isfinite(candidate) and candidate >= 1:
                scale = candidate
                break
    if not math.isfinite(scale) or scale < 1:
        scale = math.nan
    return waist, torso, head, scale


class Phase5Movement:
    def __init__(self, config, shelves):
        self.config = config
        self.shelves = shelves

    def process(self, pose, state):
        cfg = self.config
        waist, torso, head, scale = body_references(pose.keypoints)
        result = MovementResult(pose.person_id, pose.frame_number, pose.timestamp,
                                pose.pose_valid, scale, tuple(waist), tuple(torso),
                                tuple(head), {})
        state.history.poses.append(pose)
        for side, joint in (("left", 9), ("right", 10)):
            wrist = pose.keypoints[joint, :2]
            ws = state.wrists[side]
            history = state.history.wrists[side]
            feature = WristFeatures()
            result.wrists[side] = feature
            if not pose.pose_valid or not np.isfinite(wrist).all() or not math.isfinite(scale):
                # Never bridge an unobserved wrist segment or infer a shelf exit
                # from absence. A new observed entry is required after loss.
                ws.reset()
                history.clear()
                continue
            feature.available = True
            feature.waist_distance_px = float(np.linalg.norm(wrist - waist))
            feature.torso_distance_px = float(np.linalg.norm(wrist - torso))
            feature.waist_distance = feature.waist_distance_px / scale
            feature.torso_distance = feature.torso_distance_px / scale
            feature.head_distance = float(np.linalg.norm(wrist - head)) / scale
            relative = (wrist - waist) / scale
            if not np.isfinite(torso).all():
                history.clear()
            if history:
                previous = history[-1]
                dt = pose.timestamp - previous.timestamp
                if dt > 0:
                    vector = (relative - previous.relative_xy) / dt
                    feature.velocity = float(np.linalg.norm(vector))
                    feature.direction = tuple(map(float, vector))
                    feature.waist_speed = (feature.waist_distance - previous.waist) / dt
                    feature.torso_speed = (feature.torso_distance - previous.torso) / dt
                feature.displacement = float(np.linalg.norm(relative - history[0].relative_xy))
            if np.isfinite(torso).all():
                history.append(WristSample(pose.timestamp, relative, feature.waist_distance, feature.torso_distance))
            values = [sample.waist for sample in history if math.isfinite(sample.waist)]
            if values:
                feature.recent_min_waist = min(values)
                feature.recent_mean_waist = float(np.mean(values))
            ws.near_waist_frames = ws.near_waist_frames + 1 if feature.waist_distance <= cfg.near_waist else 0
            ws.near_torso_frames = ws.near_torso_frames + 1 if feature.torso_distance <= cfg.near_torso else 0
            feature.near_waist_frames = ws.near_waist_frames
            feature.near_torso_frames = ws.near_torso_frames

            def emit(name, shelf=None):
                result.events.append(MovementEvent(f"{side.upper()}_WRIST_{name}",
                    pose.person_id, side, pose.frame_number, pose.timestamp, shelf))

            observed, stable, shelf_events = self.shelves.update(ws.shelf, wrist, pose.timestamp, cfg.shelf_debounce_frames)
            feature.shelf_observation = "INSIDE" if observed else "OUTSIDE"
            feature.shelf_id = ws.shelf.current
            feature.shelf_stable = stable
            feature.dwell_frames = ws.shelf.dwell_frames
            feature.dwell_seconds = max(0.0, pose.timestamp - ws.shelf.entered_at) if ws.shelf.entered_at is not None else 0.0
            feature.recent_shelf = (ws.shelf.last_interaction is not None
                                    and pose.timestamp - ws.shelf.last_interaction <= cfg.state_timeout)
            for name, shelf in shelf_events:
                emit(name, shelf)
            for target in ("waist", "torso"):
                distance = getattr(feature, target + "_distance")
                speed = getattr(feature, target + "_speed")
                if speed < -cfg.direction_speed:
                    emit("MOVING_TOWARD_" + target.upper())
                elif speed > cfg.direction_speed:
                    emit("MOVING_AWAY_FROM_" + target.upper())
                if distance <= getattr(cfg, "near_" + target):
                    emit("NEAR_" + target.upper())
            if feature.head_distance <= cfg.near_head:
                emit("NEAR_HEAD")
        return result
