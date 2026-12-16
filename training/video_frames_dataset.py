"""[P3DCV-VIDEO] Unannotated video frames as a training source (no poses, camera optional).

Any folder of image sequences can feed the self-supervised training next to TartanAir and DL3DV:
real fisheye recordings (TUM-VI, KITTI-360 side fisheyes, GoPro / FPV videos turned into frames,
...). E-RayZer only needs images to train (photometric loss); the camera and poses are predicted.

Layout under ``data_path`` (one entry per sequence, found recursively up to ``max_depth``):
  * ``<seq>.zip``: frames inside the archive, sorted by name (``frame_glob`` filters them), or
  * ``<seq>/``: a folder with the frames directly inside (jpg / png).
A sequence's ``camera.json`` (next to the zip as ``<seq>.camera.json`` or inside the folder) may
give the true camera (training/cameras.py `camera_from_config` keys, e.g.
``{"model": "kb", "fov_deg": 195, "k": [...]}``) for logging and evaluation; without it the GT
camera fields are NaN and the sample is marked ``has_gt_camera = 0``.

Every view is centre-cropped to a square and resized to ``image_size`` (grayscale -> 3 channels).
The data mask is 1 except for black regions connected to the image border (fisheye corners),
like model.black_border_mask. Poses are unknown: ``c2w`` is the identity and ``has_gt_pose = 0``.

Frames: ``num_views`` evenly spaced frames of a window of ``min_frame_dist``..``max_frame_dist``
frames (after ``frame_stride``) at a random start; deterministic per index for val / test.
The batch fields equal those of training/camera_dataset.py, so it mixes with the group sources.
"""

from __future__ import annotations

import io
import json
import math
import os
import random
import zipfile
from dataclasses import dataclass, field
from fnmatch import fnmatch
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset

from training.cameras import camera_fields, camera_from_config

IMAGE_EXT = (".jpg", ".jpeg", ".png")


@dataclass
class _Sequence:
    name: str
    archive: Optional[str]
    frames: List[str]
    camera: Optional[Dict[str, Any]] = None
    extra: Dict[str, Any] = field(default_factory=dict)


def _read_camera(path: str) -> Optional[Dict[str, Any]]:
    if os.path.isfile(path):
        with open(path) as fh:
            return json.load(fh)
    return None


def find_sequences(root: str, frame_glob: str = "*", max_depth: int = 3, min_frames: int = 1) -> List[_Sequence]:
    seqs: List[_Sequence] = []
    root = os.path.abspath(root)
    for dirpath, dirnames, filenames in os.walk(root):
        depth = dirpath[len(root):].count(os.sep)
        if depth >= max_depth:
            dirnames[:] = []
        dirnames.sort()
        for fn in sorted(filenames):
            if fn.endswith(".zip"):
                path = os.path.join(dirpath, fn)
                with zipfile.ZipFile(path) as zf:
                    frames = sorted(
                        n for n in zf.namelist()
                        if n.lower().endswith(IMAGE_EXT) and fnmatch(os.path.basename(n), frame_glob)
                    )
                cam = _read_camera(path[:-4] + ".camera.json")
                if cam is None:
                    with zipfile.ZipFile(path) as zf:
                        if "camera.json" in zf.namelist():
                            cam = json.loads(zf.read("camera.json"))
                if len(frames) >= min_frames:
                    seqs.append(_Sequence(os.path.relpath(path[:-4], root), path, frames, cam))
        frames = sorted(
            os.path.join(dirpath, fn) for fn in filenames
            if fn.lower().endswith(IMAGE_EXT) and fnmatch(fn, frame_glob)
        )
        if len(frames) >= min_frames:
            cam = _read_camera(os.path.join(dirpath, "camera.json"))
            seqs.append(_Sequence(os.path.relpath(dirpath, root) or ".", None, frames, cam))
    return seqs


def border_black_mask(image: torch.Tensor, threshold: float = 0.01) -> torch.Tensor:
    """[3, S, S] in [0, 1] -> [1, S, S] float, 0 on black regions connected to the image border."""
    import cv2

    black = (image.max(dim=0).values <= threshold).numpy().astype(np.uint8)
    n, labels = cv2.connectedComponents(black, connectivity=4)
    border = set(np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]))) - {0}
    invalid = np.isin(labels, list(border)) & (black > 0)
    return torch.from_numpy(~invalid).float()[None]


class VideoFramesDataset(Dataset):
    def __init__(
        self,
        data_path: str,
        *,
        image_size: int = 256,
        num_views: int = 10,
        split: str = "train",
        min_frame_dist: int = 9,
        max_frame_dist: int = 45,
        frame_stride: int = 1,
        frame_glob: str = "*",
        sequences: Optional[Sequence[str]] = None,      # keep only these (fnmatch patterns)
        exclude: Optional[Sequence[str]] = None,
        data_repeat: int = 1,
        samples_per_sequence: int = 2,                  # val / test
        seed: int = 0,
        source_name: str = "video",
        black_threshold: float = 0.01,
    ) -> None:
        super().__init__()
        self.image_size = int(image_size)
        self.num_views = int(num_views)
        self.split = split
        self.deterministic = split in ("val", "test", "eval")
        self.min_dist = int(min_frame_dist)
        self.max_dist = int(max_frame_dist)
        self.stride = max(1, int(frame_stride))
        self.data_repeat = max(1, int(data_repeat))
        self.samples_per_sequence = max(1, int(samples_per_sequence))
        self.seed = int(seed)
        self.source_name = source_name
        self.black_threshold = float(black_threshold)
        need = self.min_dist * self.stride + 1
        seqs = find_sequences(data_path, frame_glob, min_frames=max(need, self.num_views))
        if sequences:
            seqs = [s for s in seqs if any(fnmatch(s.name, p) for p in sequences)]
        if exclude:
            seqs = [s for s in seqs if not any(fnmatch(s.name, p) for p in exclude)]
        if not seqs:
            raise RuntimeError(f"VideoFramesDataset: no sequence with >= {need} frames under {data_path}")
        self.sequences = seqs
        self._zip_cache: Dict[Any, zipfile.ZipFile] = {}
        self.current_iteration = 0

    def update_iteration(self, iteration: int) -> None:
        self.current_iteration = int(iteration)

    def __len__(self) -> int:
        n = len(self.sequences)
        return n * (self.samples_per_sequence if self.deterministic else self.data_repeat)

    # --- frames -----------------------------------------------------------------------------------

    def _zip(self, path: str) -> zipfile.ZipFile:
        key = (os.getpid(), path)
        if key not in self._zip_cache:
            self._zip_cache[key] = zipfile.ZipFile(path)
        return self._zip_cache[key]

    def _load(self, seq: _Sequence, i: int) -> torch.Tensor:
        entry = seq.frames[i]
        raw = self._zip(seq.archive).read(entry) if seq.archive else open(entry, "rb").read()
        img = Image.open(io.BytesIO(raw)).convert("RGB")
        w, h = img.size
        s = min(w, h)
        img = img.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s))
        img = img.resize((self.image_size, self.image_size), Image.BICUBIC)
        return torch.from_numpy(np.asarray(img, dtype=np.uint8).copy()).permute(2, 0, 1).float() / 255.0

    def _indices(self, n_frames: int, rng: random.Random) -> List[int]:
        span_max = min(self.max_dist, (n_frames - 1) // self.stride)
        span = rng.randint(min(self.min_dist, span_max), span_max) * self.stride
        start = rng.randint(0, n_frames - 1 - span)
        idx = np.linspace(start, start + span, self.num_views).round().astype(int).tolist()
        return idx

    def __getitem__(self, index: int) -> Dict[str, Any]:
        n = len(self.sequences)
        seq_idx = index % n
        seq = self.sequences[seq_idx]
        if self.deterministic:
            rng = random.Random((self.seed * 1_000_003 + seq_idx) * 1_009 + index // n)
        else:
            rng = random.Random()
        indices = self._indices(len(seq.frames), rng)
        images = torch.stack([self._load(seq, i) for i in indices])
        mask = torch.stack([border_black_mask(im, self.black_threshold) for im in images])
        v = len(indices)
        if seq.camera is not None:
            fields = camera_fields(camera_from_config(seq.camera), v)
            has_cam = 1
        else:
            nan = float("nan")
            fields = {
                "fxfycxcy": torch.full((v, 4), nan),
                "camera_model": torch.tensor(-1, dtype=torch.long),
                "camera_params": torch.full((4,), nan),
                "camera_fov_deg": torch.tensor(nan),
                "gt_radial_coeffs": torch.full((v, 4), nan),
                "camera_family": torch.tensor(-1, dtype=torch.long),
            }
            has_cam = 0
        image_indices = torch.tensor(indices, dtype=torch.long)[:, None]
        tag = f"w{index // n}" if self.deterministic else "train"
        return {
            "image": images,
            "c2w": torch.eye(4).repeat(v, 1, 1),
            "index": torch.cat([image_indices, torch.full_like(image_indices, seq_idx)], dim=-1),
            "data_mask": mask,
            **fields,
            "has_gt_camera": torch.tensor(has_cam, dtype=torch.long),
            "has_gt_pose": torch.tensor(0, dtype=torch.long),
            "sample_id": f"{self.source_name}/{seq.name}/{tag}",
            "source": self.source_name,
            "environment": seq.name.split(os.sep)[0],
            "trajectory": seq.name,
            "camera_id": "unknown" if not has_cam else str(seq.camera.get("model", "?")),
            "frames": ",".join(str(i) for i in indices),
        }
