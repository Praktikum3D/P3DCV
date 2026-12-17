"""[P3DCV-SCANNETPP] ScanNet++ DSLR: real fisheye images with exact calibration, in the group batch format.

The cluster keeps ScanNet++ read-only and packed in /mnt/datasets/scannetpp. A job mounts the zip
(slurm/mount_scannetpp.sh: mount-zip, FUSE, read lazily, nothing is copied into our quota) and points
``data_path`` at the mounted folder, which holds ``data/<scene>/dslr/...``. ``splits_path`` is the
mounted splits.zip (``splits/nvs_sem_train.txt`` ...).

Per scene this reads ``dslr/nerfstudio/transforms.json`` (one camera per scene: OPENCV_FISHEYE,
i.e. Kannala-Brandt theta_d = theta (1 + k1 theta^2 + k2 theta^4 + k3 theta^6 + k4 theta^8), poses as
OpenGL camera-to-world) and ``dslr/resized_images/<name>.JPG`` (1752 x 1168). It does not read the
COLMAP text files: images.txt carries every 2D point and is megabytes per scene.

A view: the largest square around the principal point, resized to ``image_size``. A crop leaves the
KB model unchanged (only the principal point moves), so the ground truth camera is exactly
``Camera("kb", fov, k=(k1..k4))`` with the scene's own coefficients, and fxfycxcy is the exact one of
the crop. The DSLR frame is a full frame (no image circle), so data_mask is all ones.

Poses are COLMAP's (metric up to the scene's own scale, not exact like TartanAir), converted to the
OpenCV convention of the repository (x right, y down, z forward): c2w_cv = c2w_gl diag(1, -1, -1, 1).

Splits (``split``):
  * ``test``: the official ``nvs_sem_val`` scenes (held out of every ScanNet++ training list),
  * ``val``:  ``val_scenes`` scenes drawn with ``seed`` from ``nvs_sem_train``,
  * ``train``: the rest of ``nvs_sem_train``.
val / test are deterministic: ``windows_per_trajectory`` fixed windows per scene, ``eval_frame_dist``
frames wide, like the TartanAir group loader. Frames flagged ``is_bad`` are dropped.
"""

from __future__ import annotations

import json
import math
import os
import random
from functools import lru_cache
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from training.cameras import Camera, camera_fields

GL_TO_CV = np.diag([1.0, -1.0, -1.0, 1.0])
"""Right factor that turns an OpenGL camera-to-world (y up, z backwards) into an OpenCV one."""

SPLIT_FILES = {"train": "nvs_sem_train.txt", "test": "nvs_sem_val.txt"}


def read_scene_list(path: str) -> List[str]:
    with open(path, "r", encoding="utf-8") as handle:
        return [line.strip() for line in handle if line.strip() and not line.startswith("#")]


def _find_split_dir(splits_path: str) -> str:
    """The folder that holds nvs_sem_train.txt (the zip mounts it one level down, ``splits/``)."""
    for candidate in (splits_path, os.path.join(splits_path, "splits")):
        if os.path.exists(os.path.join(candidate, SPLIT_FILES["train"])):
            return candidate
    raise FileNotFoundError(f"no {SPLIT_FILES['train']} under {splits_path}")


def scenes_of_split(splits_path: str, split: str, *, val_scenes: int = 20, seed: int = 0) -> List[str]:
    """Scene ids of a split, see the module docstring. Deterministic for a given seed."""
    split_dir = _find_split_dir(splits_path)
    if split == "test":
        return read_scene_list(os.path.join(split_dir, SPLIT_FILES["test"]))
    train = sorted(read_scene_list(os.path.join(split_dir, SPLIT_FILES["train"])))
    held = set(random.Random(seed).sample(train, min(int(val_scenes), len(train))))
    if split == "val":
        return [s for s in train if s in held]
    if split == "train":
        return [s for s in train if s not in held]
    raise ValueError(f"unknown split {split!r}, expected train, val or test")


def load_scene_meta(scene_dir: str) -> Dict[str, Any]:
    """Camera and frames of one scene from dslr/nerfstudio/transforms.json.

    -> {"w", "h", "fx", "fy", "cx", "cy", "k": (k1..k4), "names": [file, ...] sorted,
        "c2w": float64 [n, 4, 4] OpenCV}. Frames with ``is_bad`` are dropped."""
    with open(os.path.join(scene_dir, "dslr", "nerfstudio", "transforms.json"), "r", encoding="utf-8") as handle:
        meta = json.load(handle)
    model = str(meta.get("camera_model", "OPENCV_FISHEYE")).upper()
    if model != "OPENCV_FISHEYE":
        raise ValueError(f"{scene_dir}: camera model {model}, expected OPENCV_FISHEYE")
    frames = [f for f in meta["frames"] if not f.get("is_bad", False)]
    frames.sort(key=lambda f: f["file_path"])
    c2w = np.stack([np.asarray(f["transform_matrix"], dtype=np.float64) @ GL_TO_CV for f in frames]) if frames else np.zeros((0, 4, 4))
    return {
        "w": int(meta["w"]),
        "h": int(meta["h"]),
        "fx": float(meta["fl_x"]),
        "fy": float(meta["fl_y"]),
        "cx": float(meta["cx"]),
        "cy": float(meta["cy"]),
        "k": tuple(float(meta.get(f"k{i}", 0.0)) for i in range(1, 5)),
        "names": [os.path.basename(f["file_path"]) for f in frames],
        "c2w": c2w,
    }


def square_crop_box(w: int, h: int, cx: float, cy: float) -> Tuple[int, int, int]:
    """(x0, y0, side) of the largest square inside the image, centred on the principal point as far
    as the borders allow."""
    side = min(w, h)
    x0 = int(round(min(max(cx - side / 2.0, 0.0), w - side)))
    y0 = int(round(min(max(cy - side / 2.0, 0.0), h - side)))
    return x0, y0, side


def crop_intrinsics(meta: Mapping[str, Any]) -> Tuple[torch.Tensor, Tuple[int, int, int]]:
    """Normalised fxfycxcy [4] of the square crop (repository convention: pixel centres at x + 0.5,
    so the crop only shifts the principal point) and the crop box."""
    x0, y0, side = square_crop_box(meta["w"], meta["h"], meta["cx"], meta["cy"])
    f4 = torch.tensor(
        [meta["fx"] / side, meta["fy"] / side, (meta["cx"] - x0) / side, (meta["cy"] - y0) / side],
        dtype=torch.float32,
    )
    return f4, (x0, y0, side)


def scene_camera(meta: Mapping[str, Any]) -> Camera:
    """The ground truth camera of the square crop: Kannala-Brandt with the scene's coefficients and
    the field of view the crop width spans (focal length = mean of fx and fy)."""
    f4, _ = crop_intrinsics(meta)
    return Camera.from_focal("kb", float(f4[:2].mean()), k=meta["k"])


class ScanNetppDSLRDataset(Dataset):
    """ScanNet++ DSLR scenes in the batch format of the group loader (training/camera_dataset.py)."""

    def __init__(
        self,
        data_path: str,
        *,
        splits_path: Optional[str] = None,
        split: str = "train",
        image_size: int = 256,
        num_views: int = 10,
        view_selector: Optional[Mapping[str, Any]] = None,
        windows_per_trajectory: int = 2,
        eval_frame_dist: Optional[int] = None,
        val_scenes: int = 20,
        seed: int = 0,
        source_name: str = "scannetpp",
        data_repeat: int = 1,
        max_scenes: Optional[int] = None,
        max_resample_tries: int = 20,
    ) -> None:
        self.root = os.path.expanduser(str(data_path))
        data_dir = os.path.join(self.root, "data")
        self.data_dir = data_dir if os.path.isdir(data_dir) else self.root
        self.split = str(split)
        self.image_size = int(image_size)
        self.num_views = int(num_views)
        selector = dict(view_selector or {})
        self.min_frame_dist = int(selector.get("min_frame_dist", 9))
        self.max_frame_dist = int(selector.get("max_frame_dist", 30))
        self.windows_per_trajectory = max(1, int(windows_per_trajectory))
        self.eval_frame_dist = int(eval_frame_dist) if eval_frame_dist is not None else self.max_frame_dist
        self.source_name = str(source_name)
        self.data_repeat = max(1, int(data_repeat))
        self.max_resample_tries = max(1, int(max_resample_tries))
        scenes = scenes_of_split(splits_path or self.root, self.split, val_scenes=val_scenes, seed=seed)
        # scenes of the list that the DSLR archive has (the zip holds a subset of all scenes)
        self.scenes = [
            s for s in scenes if os.path.exists(os.path.join(self.data_dir, s, "dslr", "nerfstudio", "transforms.json"))
        ]
        if max_scenes is not None:
            self.scenes = self.scenes[: int(max_scenes)]
        if not self.scenes:
            raise RuntimeError(f"no ScanNet++ DSLR scene of split {self.split} under {self.data_dir}")
        self.trajectories = self.scenes  # name used by the validation report

    # --- indexing -------------------------------------------------------------------------------

    @property
    def deterministic(self) -> bool:
        return self.split in ("val", "test")

    def __len__(self) -> int:
        if self.deterministic:
            return len(self.scenes) * self.windows_per_trajectory
        return len(self.scenes) * self.data_repeat

    def update_iteration(self, iteration: int) -> None:  # interface of the other sources
        pass

    def meta(self, scene_idx: int) -> Dict[str, Any]:
        return _cached_meta(os.path.join(self.data_dir, self.scenes[scene_idx]))

    def eval_views(self, num_frames: int, window: int) -> List[int]:
        if num_frames < self.num_views:
            return []
        span = max(self.num_views - 1, min(self.eval_frame_dist, num_frames - 1))
        starts = np.linspace(0, max(num_frames - 1 - span, 0), self.windows_per_trajectory)
        start = int(round(starts[window]))
        return np.linspace(start, start + span, self.num_views).round().astype(int).tolist()

    def train_views(self, num_frames: int) -> List[int]:
        if num_frames < self.num_views:
            return []
        hi = min(self.max_frame_dist, num_frames - 1)
        lo = min(max(self.min_frame_dist, self.num_views - 1), hi)
        span = int(np.random.randint(lo, hi + 1))
        start = int(np.random.randint(0, num_frames - span))
        inner = np.sort(np.random.choice(np.arange(start + 1, start + span), self.num_views - 2, replace=False))
        return [start, *inner.tolist(), start + span]

    # --- loading --------------------------------------------------------------------------------

    def load_view(self, scene_idx: int, name: str, box: Tuple[int, int, int]) -> torch.Tensor:
        path = os.path.join(self.data_dir, self.scenes[scene_idx], "dslr", "resized_images", name)
        x0, y0, side = box
        with Image.open(path) as image:
            image = image.convert("RGB").crop((x0, y0, x0 + side, y0 + side))
            image = image.resize((self.image_size, self.image_size), Image.BICUBIC, reducing_gap=3.0)
            array = np.asarray(image, dtype=np.uint8)
        return torch.from_numpy(array.copy()).permute(2, 0, 1).float() / 255.0

    def __getitem__(self, index: int) -> Dict[str, Any]:
        if self.deterministic:
            scene_idx, window = divmod(index, self.windows_per_trajectory)
            meta = self.meta(scene_idx)
            indices = self.eval_views(len(meta["names"]), window)
            if len(indices) < self.num_views:
                raise RuntimeError(f"{self.scenes[scene_idx]} has fewer than {self.num_views} good frames")
            return self.sample(scene_idx, meta, indices, f"w{window}")
        for attempt in range(self.max_resample_tries):
            scene_idx = index % len(self.scenes) if attempt == 0 else int(np.random.randint(len(self.scenes)))
            meta = self.meta(scene_idx)
            indices = self.train_views(len(meta["names"]))
            if len(indices) == self.num_views:
                return self.sample(scene_idx, meta, indices, "train")
        raise RuntimeError(f"Could not sample {self.num_views} ScanNet++ views after {self.max_resample_tries} tries")

    def sample(self, scene_idx: int, meta: Mapping[str, Any], indices: Sequence[int], tag: str) -> Dict[str, Any]:
        f4, box = crop_intrinsics(meta)
        camera = scene_camera(meta)
        v = len(indices)
        images = torch.stack([self.load_view(scene_idx, meta["names"][i], box) for i in indices], dim=0)
        fields = camera_fields(camera, v)
        fields["fxfycxcy"] = f4[None].expand(v, -1).contiguous()  # exact intrinsics of the crop
        scene = self.scenes[scene_idx]
        image_indices = torch.tensor(list(indices), dtype=torch.long).unsqueeze(-1)
        return {
            "image": images,
            "c2w": torch.from_numpy(meta["c2w"][list(indices)]).float(),
            "index": torch.cat([image_indices, torch.full_like(image_indices, scene_idx)], dim=-1),
            "data_mask": torch.ones(v, 1, self.image_size, self.image_size),
            **fields,
            "sample_id": f"{self.source_name}/{scene}/{tag}/{camera.camera_id}",
            "source": self.source_name,
            "environment": self.source_name,
            "trajectory": scene,
            "camera_id": camera.camera_id,
            "frames": ",".join(str(int(i)) for i in indices),
        }


@lru_cache(maxsize=4096)
def _cached_meta(scene_dir: str) -> Dict[str, Any]:
    return load_scene_meta(scene_dir)
