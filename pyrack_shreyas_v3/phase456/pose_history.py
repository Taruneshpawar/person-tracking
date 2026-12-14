from collections import deque
from dataclasses import dataclass
import numpy as np


@dataclass
class WristSample:
    timestamp: float
    relative_xy: np.ndarray
    waist: float
    torso: float


class PoseHistory:
    def __init__(self, length):
        self.poses = deque(maxlen=length)
        self.wrists = {side: deque(maxlen=length) for side in ("left", "right")}

    def clear_wrist(self, side):
        self.wrists[side].clear()
