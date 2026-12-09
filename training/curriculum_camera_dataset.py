"""[P3DCV-GROUP] The group loader (training/camera_dataset.py) with the angle curriculum of this branch.

`CameraTartanAirDataset` picks a training sample's frames with `TartanAirDataset._select_views`.
The selector of this branch needs the trajectory (its "angle" type reads the poses) and, for
deterministic samples, a seeded generator. These two hooks pass them on, so the curriculum stages
(`training.curriculum.stages`) and the validation levels keep working on top of the group loader.
Zoom is gone: the group loader draws a different camera per sample instead (`dataset.cameras`).
"""

from __future__ import annotations

import random
from typing import List

from training.camera_dataset import CameraTartanAirDataset


class CurriculumCameraTartanAirDataset(CameraTartanAirDataset):
    def _train_views(self, num_frames: int, traj_idx: int) -> List[int]:
        return self._select_views(num_frames, traj_idx, random)

    def _eval_views(self, num_frames: int, window: int, traj_idx: int = 0) -> List[int]:
        if str(self.view_selector.get("type", "two_frame")) != "angle":
            return super()._eval_views(num_frames, window, traj_idx)
        # the same frames for the same (seed, trajectory, window), whatever the step
        rng = random.Random((self.seed * 1_000_003 + traj_idx) * 1_009 + window)
        return self._select_views(num_frames, traj_idx, rng)
