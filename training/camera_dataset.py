"""One data loader for every camera type: TartanAir frames seen through a camera chosen in the config.

`CameraTartanAirDataset` reads TartanAir V2 trajectories like `TartanAirDataset` and then either

* resamples every view of a sample to a camera from ``cameras`` (needs the 195 degree ``lcam_fish``
  source, which contains every forward looking camera up to 195 degrees exactly), or
* keeps the native camera (``cameras: native``): lcam_fish is an equidistant 195 degree fisheye,
  lcam_front a 90 degree pinhole.

Every sample carries the same fields whatever the camera, so models, losses and metrics of the
whole group can rely on them:

    image [v, 3, S, S]   fxfycxcy [v, 4] (normalised, true focal length)   c2w [v, 4, 4]
    index [v, 2]         data_mask [v, 1, S, S] (1 where the camera images the scene)
    camera_model []      camera_params [4]      camera_fov_deg []          (see training/cameras.py)
    gt_radial_coeffs [v, 4], camera_family []   (KB head of colin-tests)
    sample_id, source, environment, trajectory, camera_id, frames   (strings, for the test report)

The split (train / val / test environments) comes from the group split file, see training/splits.py.
val and test are deterministic: ``windows_per_trajectory`` fixed view windows per trajectory, the
same cameras for the same seed, so every model is scored on the same pixels.

`DL3DVCameraDataset` wraps the DL3DV loader and adds the same fields (pinhole, true intrinsics).
"""

from __future__ import annotations

import math
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset

from training.cameras import (
    TARTANAIR_FISHEYE_FOV_DEG,
    TARTANAIR_PINHOLE_FOV_DEG,
    Camera,
    CameraSampler,
    camera_fields,
    pixel_rays,
)
from training.splits import environment_of, filter_tartanair, load_split_file
from training.camera_augmentation import AugCamera, fit_ucm_alpha
from training.tartanair_dataset import TartanAirDataset, _TrajectoryRecord, _assert_no_held_out_environments

DEFAULT_SUPERSAMPLE = 2
"""Render at twice the output size and average down, as alex-developer's camera augmentation does."""


def _record_location(record: _TrajectoryRecord) -> str:
    if record.archive_path is not None:
        return record.archive_path
    if record.frame_entries:
        return record.frame_entries[0]
    return record.name


def _trajectory_name(record: _TrajectoryRecord) -> str:
    return record.name.rsplit("/", 1)[-1]


# --- resampling -------------------------------------------------------------------------------


def _source_rays_to_grid(camera: Camera, size: int, source_fov_deg: float) -> Tuple[torch.Tensor, torch.Tensor]:
    """grid_sample grid [1, size, size, 2] into an equidistant source of the given field of view,
    and the mask [size, size] of output pixels both the camera and the source image."""
    rays, valid = pixel_rays(camera, size)
    theta = torch.atan2(torch.linalg.norm(rays[..., :2], dim=-1), rays[..., 2])
    phi = torch.atan2(rays[..., 1], rays[..., 0])
    half_source = math.radians(source_fov_deg) / 2.0
    valid = valid & (theta <= half_source)
    # Source: r = f_src * theta with f_src = W / rad(fov), centre at W / 2. In grid_sample units
    # (align_corners=False, -1 and 1 at the outer pixel edges) that is r_norm = 2 r / W.
    r_norm = 2.0 * theta / math.radians(source_fov_deg)
    grid = torch.stack([r_norm * torch.cos(phi), r_norm * torch.sin(phi)], dim=-1)
    return grid[None].float(), valid


def camera_data_mask(camera: Camera, size: int, source_fov_deg: Optional[float] = None, supersample: int = DEFAULT_SUPERSAMPLE) -> torch.Tensor:
    """[1, size, size] float mask of the pixels a camera images (and the source covers)."""
    big = size * max(1, int(supersample))
    if source_fov_deg is None:
        _, valid = pixel_rays(camera, big)
    else:
        _, valid = _source_rays_to_grid(camera, big, source_fov_deg)
    mask = valid.float()[None, None]
    if big != size:
        mask = F.avg_pool2d(mask, big // size)
    return (mask[0] > 0.999).float()


def remap_equidistant(
    frames: Sequence[np.ndarray],
    camera: Camera,
    size: int,
    *,
    source_fov_deg: float = TARTANAIR_FISHEYE_FOV_DEG,
    supersample: int = DEFAULT_SUPERSAMPLE,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Resample square equidistant fisheye frames (H x W x 3 uint8, e.g. lcam_fish) to `camera`.

    Returns images [v, 3, size, size] in [0, 1] (black where the camera images nothing) and the
    data mask [v, 1, size, size]. Torch only (grid_sample), so no OpenCV is needed.
    """
    ss = max(1, int(supersample))
    big = size * ss
    grid, valid = _source_rays_to_grid(camera, big, source_fov_deg)
    mask = valid.float()[None, None]
    if ss > 1:
        mask = F.avg_pool2d(mask, ss)
    mask = (mask > 0.999).float()
    images = []
    for frame in frames:
        if frame.shape[0] != frame.shape[1]:
            raise ValueError(f"the equidistant source must be square, got {frame.shape[:2]}")
        src = torch.from_numpy(np.array(frame, dtype=np.uint8, copy=True)).permute(2, 0, 1)[None].float() / 255.0
        out = F.grid_sample(src, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
        out = out * valid.float()[None, None]
        if ss > 1:
            out = F.avg_pool2d(out, ss)
        images.append((out * mask)[0].clamp(0.0, 1.0))
    v = len(images)
    return torch.stack(images, dim=0), mask.expand(v, 1, size, size).contiguous()


def _aug_fields(camera: Camera) -> Dict[str, torch.Tensor]:
    """The `aug_*` fields that train.py on alex-developer scores the camera heads with (wandb only).

    alpha is the UCM alpha that describes the camera: 0 for pinhole, exact for UCM, a least squares
    fit for the equidistant fisheye, NaN where no single UCM alpha is defined (EUCM with beta != 1,
    KB), which train.py skips. The codes 0, 1, 2 agree with training/camera_augmentation.py.
    """
    if camera.model == "pinhole":
        alpha = 0.0
    elif camera.model == "ucm" or (camera.model == "eucm" and abs(float(camera.beta) - 1.0) < 1e-9):
        alpha = float(camera.alpha)
    elif camera.model == "fisheye":
        alpha = float(fit_ucm_alpha(float(camera.fov_deg)))
    else:
        alpha = float("nan")
    return {
        "aug_fov_true": torch.tensor(float(camera.fov_deg), dtype=torch.float32),
        "aug_alpha_true": torch.tensor(alpha, dtype=torch.float32),
        "aug_model": torch.tensor(camera.code, dtype=torch.long),
    }


# --- TartanAir ---------------------------------------------------------------------------------


class CameraTartanAirDataset(TartanAirDataset):
    """TartanAir trajectories seen through configurable cameras, restricted to one group split."""

    def __init__(
        self,
        dataset_path: str,
        *,
        split: str = "train",
        split_file: Optional[str] = None,
        cameras: Union[None, str, Dict[str, Any]] = None,
        supersample: int = DEFAULT_SUPERSAMPLE,
        windows_per_trajectory: int = 2,
        eval_frame_dist: Optional[int] = None,
        seed: int = 0,
        source_name: str = "tartanair",
        **kwargs: Any,
    ) -> None:
        self.split = str(split)
        deterministic = self.split in ("val", "test")
        is_eval = deterministic or bool(kwargs.get("is_eval", False))
        # The base class refuses held out environments anywhere under the data root before this class
        # gets to apply the group split, so it is built in eval mode and the guard runs below on the
        # trajectories the split keeps for training.
        kwargs["is_eval"] = True
        super().__init__(dataset_path, **kwargs)
        self.is_eval = is_eval

        self.split_def = load_split_file(split_file)
        self.trajectories = filter_tartanair(self.trajectories, self.split, self.split_def, _record_location)
        if self.split == "train":
            _assert_no_held_out_environments(self.trajectories, self.dataset_path)
        found = {environment_of(_record_location(r)) for r in self.trajectories}
        missing = [e for e in self.split_def["tartanair"].get(self.split, []) if e not in found]
        if missing and self.split != "train":
            print(f"WARNING: {self.split} environments not under {self.dataset_path}: {missing}", flush=True)

        self.sampler = CameraSampler(cameras, seed=seed, deterministic=deterministic)
        self.supersample = max(1, int(supersample))
        self.seed = int(seed)
        self.source_name = str(source_name)
        self.windows_per_trajectory = max(1, int(windows_per_trajectory))
        self.eval_frame_dist = eval_frame_dist
        self.source_is_fisheye = "fish" in str(self.camera_name or "")
        if not self.sampler.native and not self.source_is_fisheye:
            raise ValueError(
                "resampling to other cameras needs the 195 degree fisheye source, set camera_name: lcam_fish "
                f"(got {self.camera_name!r}) or cameras: native"
            )
        self.native_camera = Camera(
            "fisheye" if self.source_is_fisheye else "pinhole",
            TARTANAIR_FISHEYE_FOV_DEG if self.source_is_fisheye else TARTANAIR_PINHOLE_FOV_DEG,
        )

    # --- indexing -------------------------------------------------------------------------------

    @property
    def deterministic(self) -> bool:
        return self.split in ("val", "test")

    def __len__(self) -> int:
        if self.deterministic:
            return len(self.trajectories) * self.windows_per_trajectory * self.sampler.multiplicity
        return len(self.trajectories) * self.data_repeat

    def _eval_location(self, index: int) -> Tuple[int, int, int]:
        """(trajectory, window, camera variant) of a deterministic index."""
        per_traj = self.windows_per_trajectory * self.sampler.multiplicity
        traj_idx, rest = divmod(index, per_traj)
        window, variant = divmod(rest, self.sampler.multiplicity)
        return traj_idx, window, variant

    def _eval_views(self, num_frames: int, window: int) -> List[int]:
        dist = self.eval_frame_dist
        if dist is None:
            dist = int(self.view_selector.get("max_frame_dist", self.view_selector.get("min_frame_dist", 48)))
        span = max(self.num_views - 1, min(int(dist), num_frames - 1))
        if num_frames < self.num_views:
            return []
        starts = np.linspace(0, max(num_frames - 1 - span, 0), self.windows_per_trajectory)
        start = int(round(starts[window]))
        return np.linspace(start, start + span, self.num_views).round().astype(int).tolist()

    # --- loading --------------------------------------------------------------------------------

    def _native_frame(self, record: _TrajectoryRecord, frame_idx: int) -> np.ndarray:
        entry = record.frame_entries[frame_idx]
        if record.archive_path is not None:
            import io

            raw = self._get_zip(record.archive_path).read(entry)
            image = Image.open(io.BytesIO(raw)).convert("RGB")
        else:
            image = Image.open(entry).convert("RGB")
        return np.asarray(image, dtype=np.uint8)

    def _views(
        self, record: _TrajectoryRecord, indices: Sequence[int], camera: Optional[Camera]
    ) -> Tuple[torch.Tensor, torch.Tensor, Camera, Optional[List[np.ndarray]]]:
        """Images, data mask and camera of a sample, plus the native source frames when resampled."""
        if camera is None:
            images = [self._load_image_and_intrinsics(record, i)[0] for i in indices]
            stacked = torch.stack(images, dim=0)
            camera = self.native_camera
            size = stacked.shape[-1]
            if stacked.shape[-1] != stacked.shape[-2]:
                raise ValueError("native cameras need center_crop: true (square views)")
            # A native fisheye images its own 195 degrees only: the circle, black corners outside.
            source_fov = TARTANAIR_FISHEYE_FOV_DEG if self.source_is_fisheye else None
            mask = camera_data_mask(camera, size, source_fov, self.supersample)
            if self.source_is_fisheye:
                stacked = stacked * mask
            return stacked, mask[None].expand(len(indices), 1, size, size).contiguous(), camera, None
        frames = [self._native_frame(record, i) for i in indices]
        images, mask = remap_equidistant(
            frames, camera, self.image_size, source_fov_deg=TARTANAIR_FISHEYE_FOV_DEG, supersample=self.supersample
        )
        return images, mask, camera, frames

    def _lines(
        self,
        images: torch.Tensor,
        mask: torch.Tensor,
        frames: Optional[List[np.ndarray]],
        camera: Camera,
        record: _TrajectoryRecord,
        indices: Sequence[int],
    ) -> Dict[str, torch.Tensor]:
        """`line_pixels` and `line_count` for the line loss of alex-developer (dataset.detect_lines).

        The detection of the base loader needs the camera as an AugCamera, which knows pinhole, the
        equidistant fisheye and UCM. Other cameras fail here rather than in the collate, where samples
        with and without lines could not be stacked.
        """
        if not self.detect_lines:
            return {}
        if camera.model == "eucm" and camera.beta is not None and abs(float(camera.beta) - 1.0) < 1e-9:
            aug = AugCamera("ucm", float(camera.fov_deg), float(camera.alpha))
        elif camera.model in ("pinhole", "fisheye", "ucm"):
            aug = AugCamera(camera.model, float(camera.fov_deg), float(camera.alpha) if camera.model == "ucm" else None)
        else:
            raise ValueError(f"dataset.detect_lines supports pinhole, fisheye and ucm cameras, got {camera.model}")
        native = frames if (self.line_detect_native and self.source_is_fisheye) else None
        return self._detect_lines(images, mask, native, aug, record, indices)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        if self.deterministic:
            traj_idx, window, variant = self._eval_location(index)
            record = self.trajectories[traj_idx]
            indices = self._eval_views(len(record.frame_entries), window)
            if len(indices) < self.num_views:
                raise RuntimeError(f"{record.name} has fewer than {self.num_views} frames")
            camera = self.sampler.camera(traj_idx * self.windows_per_trajectory + window, variant)
            return self._sample(traj_idx, record, indices, camera, f"w{window}")

        for attempt in range(self.max_resample_tries):
            traj_idx = index % len(self.trajectories) if attempt == 0 else int(np.random.randint(len(self.trajectories)))
            record = self.trajectories[traj_idx]
            indices = self._select_views(len(record.frame_entries), traj_idx)
            if len(indices) < self.num_views:
                continue
            return self._sample(traj_idx, record, indices, self.sampler.camera(index), "train")
        raise RuntimeError(f"Could not sample {self.num_views} views after {self.max_resample_tries} tries")

    def _sample(self, traj_idx: int, record: _TrajectoryRecord, indices: Sequence[int], camera: Optional[Camera], tag: str) -> Dict[str, Any]:
        poses = self._load_poses(traj_idx)
        images, mask, camera, frames = self._views(record, indices, camera)
        image_indices = torch.tensor(list(indices), dtype=torch.long).unsqueeze(-1)
        environment = environment_of(_record_location(record))
        trajectory = _trajectory_name(record)
        sample = {
            "image": images,
            "c2w": torch.stack([torch.from_numpy(poses[i]).float() for i in indices], dim=0),
            "index": torch.cat([image_indices, torch.full_like(image_indices, traj_idx)], dim=-1),
            "data_mask": mask,
            **camera_fields(camera, len(indices)),
            **_aug_fields(camera),
            **self._lines(images, mask, frames, camera, record, indices),
            "sample_id": f"{self.source_name}/{environment}/{trajectory}/{tag}/{camera.camera_id}",
            "source": self.source_name,
            "environment": environment,
            "trajectory": f"{environment}/{trajectory}",
            "camera_id": camera.camera_id,
            "frames": ",".join(str(i) for i in indices),
        }
        # dataset.correspondences (training/correspondences.py): matches between the final views for
        # the epipolar losses. None unless configured, and then the sample is exactly as before.
        if getattr(self, "correspondences", None) is not None:
            sample = self.correspondences(sample)
        return sample


# --- DL3DV -------------------------------------------------------------------------------------


class DL3DVCameraDataset(Dataset):
    """Wraps a DL3DV dataset and adds the camera and report fields of CameraTartanAirDataset.

    DL3DV images are undistorted pinhole images; the field of view comes from their own fx.
    """

    def __init__(self, base: Dataset, *, source_name: str = "dl3dv") -> None:
        self.base = base
        self.source_name = source_name

    def __len__(self) -> int:
        return len(self.base)

    def update_iteration(self, iteration: int) -> None:
        if hasattr(self.base, "update_iteration"):
            self.base.update_iteration(iteration)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        sample = dict(self.base[index])
        fx = float(sample["fxfycxcy"][:, 0].mean())
        camera = Camera("pinhole", math.degrees(2.0 * math.atan(0.5 / fx)))
        fields = camera_fields(camera, sample["image"].shape[0])
        fields.pop("fxfycxcy")  # keep the dataset's own (exact, per view) intrinsics
        scene_index = int(sample["index"][0, 1])
        scene_path = getattr(self.base, "scene_paths", [""] * (scene_index + 1))[scene_index]
        scene = os.path.basename(os.path.dirname(scene_path)) or f"{scene_index:06d}"
        size = sample["image"].shape[-1]
        sample.update(fields)
        sample.update(_aug_fields(camera))
        sample.update(
            {
                "data_mask": torch.ones(sample["image"].shape[0], 1, sample["image"].shape[-2], size),
                "sample_id": f"{self.source_name}/{scene}/{camera.camera_id}",
                "source": self.source_name,
                "environment": self.source_name,
                "trajectory": scene,
                "camera_id": camera.camera_id,
                "frames": ",".join(str(int(i)) for i in sample["index"][:, 0]),
            }
        )
        return sample
