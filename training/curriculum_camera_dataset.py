"""[P3DCV-GROUP] The group loader (training/camera_dataset.py) with the angle curriculum of this branch.

`CameraTartanAirDataset` picks a training sample's frames with `TartanAirDataset._select_views`.
The selector of this branch needs the trajectory (its "angle" type reads the poses) and, for
deterministic samples, a seeded generator. These two hooks pass them on, so the curriculum stages
(`training.curriculum.stages`) and the validation levels keep working on top of the group loader.
Zoom is gone: the group loader draws a different camera per sample instead (`dataset.cameras`).

[P3DCV-CAMCURRICULUM] A curriculum stage may also set `cameras`, with the same spec as
`dataset.cameras` (e.g. `{mode: random, models: {fisheye: {fov_deg: [170, 195]}}}`). From that
stage's `from_step` on, training samples of the resampled sources (camera_name: lcam_fish) draw
their camera from it; stages without `cameras` use `dataset.cameras`. Sources with
`cameras: native` (lcam_front) and validation / test sets are not affected.
"""

from __future__ import annotations

import random
from typing import Any, Dict, List

from training.camera_dataset import CameraTartanAirDataset
from training.cameras import CameraSampler


class CurriculumCameraTartanAirDataset(CameraTartanAirDataset):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        # [P3DCV-CAMCURRICULUM] dataset.cameras, and one sampler per stage that sets cameras
        self._base_sampler = self.sampler
        self._stage_samplers: Dict[int, CameraSampler] = {}
        self._apply_stage_cameras()

    def update_iteration(self, iteration: int) -> None:
        super().update_iteration(iteration)
        self._apply_stage_cameras()

    def _apply_stage_cameras(self) -> None:
        """[P3DCV-CAMCURRICULUM] Camera sampler of the current curriculum stage (training only)."""
        if self.deterministic or self._base_sampler.native or not self.curriculum:
            return
        # the last stage up to now that sets cameras
        index, spec = -1, None
        for i, stage in enumerate(self.curriculum):
            if int(stage.get("from_step", 0)) <= self.current_iteration and stage.get("cameras") is not None:
                index, spec = i, stage["cameras"]
        if spec is None:
            self.sampler = self._base_sampler
            return
        if index not in self._stage_samplers:
            self._stage_samplers[index] = CameraSampler(dict(spec), seed=self.seed, deterministic=False)
        self.sampler = self._stage_samplers[index]

    def _train_views(self, num_frames: int, traj_idx: int) -> List[int]:
        return self._select_views(num_frames, traj_idx, random)

    def _eval_views(self, num_frames: int, window: int, traj_idx: int = 0) -> List[int]:
        if str(self.view_selector.get("type", "two_frame")) != "angle":
            return super()._eval_views(num_frames, window, traj_idx)
        # the same frames for the same (seed, trajectory, window), whatever the step
        rng = random.Random((self.seed * 1_000_003 + traj_idx) * 1_009 + window)
        return self._select_views(num_frames, traj_idx, rng)
