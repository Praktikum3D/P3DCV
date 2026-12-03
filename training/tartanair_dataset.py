from __future__ import annotations

import io
import math
import os
import random
import zipfile
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

# TartanAir NED body axes (x forward, y right, z down) -> OpenCV camera axes (x right, y down, z forward).
_R_CV_FROM_NED = np.array(
    [[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]],
    dtype=np.float64,
)


# [P3DCV-KB] TartanAir V2 fisheye cameras (camera names containing "fish", e.g.
# lcam_fish): "Linear Spherical" = equidistant r = f theta, 195 degree field of
# view, f = W / fov_rad (293.80 px at W = 1000), principal point W / 2, H / 2
# with pixel i centred at i + 0.5 (castacks/mvs_utils camera_models.py,
# LinearSphere). That is the convention of cam_info_to_plucker (x + 0.5), so
# cx = cy = 500.0 here (the same point as 499.5 in an "integer centre" convention).
TARTANAIR_FISHEYE_FOV_DEG = 195.0

# [P3DCV-KB] camera_family values (integers, so that they collate)
CAMERA_FAMILY_PINHOLE = 0
CAMERA_FAMILY_KB = 1


@dataclass(frozen=True)
class _TrajectoryRecord:
    name: str
    archive_path: Optional[str]
    frame_entries: Tuple[str, ...]
    pose_entry: Optional[str]


def _quat_xyzw_to_matrix(q: np.ndarray) -> np.ndarray:
    qx, qy, qz, qw = q / max(float(np.linalg.norm(q)), 1e-12)
    xx, yy, zz = qx * qx, qy * qy, qz * qz
    xy, xz, yz = qx * qy, qx * qz, qy * qz
    wx, wy, wz = qw * qx, qw * qy, qw * qz
    return np.array(
        [
            [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
            [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
            [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
        ],
        dtype=np.float64,
    )


def _ned_poses_to_c2w(poses: np.ndarray) -> np.ndarray:
    c2w = np.broadcast_to(np.eye(4, dtype=np.float32), (len(poses), 4, 4)).copy()
    for i, row in enumerate(poses):
        rot = _quat_xyzw_to_matrix(row[3:7]) @ _R_CV_FROM_NED.T
        c2w[i, :3, :3] = rot.astype(np.float32)
        c2w[i, :3, 3] = row[:3].astype(np.float32)
    return c2w


def _read_manifest_lines(path: Path) -> List[Path]:
    entries: List[Path] = []
    with path.open("r", encoding="utf-8") as handle:
        for raw in handle:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            item = Path(line)
            if not item.is_absolute():
                item = (path.parent / item).resolve()
            entries.append(item)
    return entries


def _index_zip_archive(archive_path: Path) -> List[_TrajectoryRecord]:
    frames: Dict[str, List[str]] = defaultdict(list)
    poses: Dict[str, str] = {}
    with zipfile.ZipFile(archive_path) as zf:
        for name in zf.namelist():
            parts = Path(name).parts
            traj = next((p for p in parts if p.startswith("P") and p[1:].isdigit()), None)
            if traj is None:
                continue
            if name.endswith(".png"):
                frames[traj].append(name)
            elif Path(name).name.startswith("pose_") and name.endswith(".txt"):
                poses[traj] = name

    records: List[_TrajectoryRecord] = []
    prefix = f"{archive_path.parent.parent.name}/{archive_path.parent.name}/{archive_path.stem}"
    for traj in sorted(frames):
        records.append(
            _TrajectoryRecord(
                name=f"{prefix}/{traj}",
                archive_path=str(archive_path),
                frame_entries=tuple(sorted(frames[traj])),
                pose_entry=poses.get(traj),
            )
        )
    return records


def _index_unpacked_dir(root: Path, camera_name: Optional[str]) -> List[_TrajectoryRecord]:
    records: List[_TrajectoryRecord] = []
    img_dir_pattern = f"image_{camera_name}" if camera_name else "image_*"
    for img_dir in sorted(root.rglob(img_dir_pattern)):
        if not img_dir.is_dir():
            continue
        pngs = sorted(str(p) for p in img_dir.glob("*.png"))
        if not pngs:
            continue
        traj_dir = img_dir.parent
        pose_candidates = sorted(traj_dir.glob("pose_*.txt"))
        pose_path = str(pose_candidates[0]) if pose_candidates else None
        records.append(
            _TrajectoryRecord(
                name=str(traj_dir.relative_to(root)) if traj_dir != root else traj_dir.name,
                archive_path=None,
                frame_entries=tuple(pngs),
                pose_entry=pose_path,
            )
        )
    return records


def _discover_trajectories(
    data_path: str,
    *,
    camera_name: Optional[str] = None,
) -> List[_TrajectoryRecord]:
    root = Path(data_path).expanduser().resolve()
    if not root.exists():
        raise FileNotFoundError(f"TartanAir data path not found: {root}")

    targets: List[Path]
    if root.is_file() and root.suffix == ".txt":
        targets = _read_manifest_lines(root)
    else:
        targets = [root]

    records: List[_TrajectoryRecord] = []
    expected_zip = f"image_{camera_name}.zip" if camera_name else None

    for target in targets:
        if target.is_file() and target.suffix == ".zip":
            if expected_zip and target.name != expected_zip:
                continue
            records.extend(_index_zip_archive(target))
        elif target.is_dir():
            zip_pattern = expected_zip or "image_*.zip"
            zips = sorted(target.rglob(zip_pattern))
            if zips:
                for zp in zips:
                    records.extend(_index_zip_archive(zp))
            else:
                records.extend(_index_unpacked_dir(target, camera_name))
        else:
            raise ValueError(f"Unsupported TartanAir entry: {target}")

    if not records:
        raise ValueError(f"No TartanAir trajectories found under {root} (camera_name={camera_name!r})")
    return records


def _name_matches(name: str, wanted: Sequence[str]) -> bool:
    """[P3DCV-CURRICULUM] A trajectory name like "Env/Data_hard/image_lcam_fish/P000"
    matches an entry equal to the whole name, to its last part ("P000"), or to a
    leading part of it ("Env", "Env/Data_hard")."""
    for item in wanted:
        item = str(item).strip("/")
        if name == item or name.rsplit("/", 1)[-1] == item or name.startswith(item + "/"):
            return True
    return False


def split_holdout(
    records: Sequence[_TrajectoryRecord],
    holdout_trajectories: Optional[Sequence[str]] = None,
    holdout_fraction: float = 0.0,
) -> Tuple[List[_TrajectoryRecord], List[_TrajectoryRecord]]:
    """[P3DCV-CURRICULUM] (train, val) split of the trajectories. Explicit
    holdout_trajectories (names, "P00x", or whole environments) win; otherwise
    every k-th trajectory in sorted order with k = round(1 / holdout_fraction),
    at least one, never all. Deterministic: the same data gives the same split."""
    records = sorted(records, key=lambda r: r.name)
    if holdout_trajectories:
        val = [r for r in records if _name_matches(r.name, holdout_trajectories)]
        if not val:
            raise ValueError(f"No trajectory matches holdout_trajectories={list(holdout_trajectories)}")
    elif holdout_fraction and holdout_fraction > 0 and len(records) > 1:
        k = max(2, int(round(1.0 / float(holdout_fraction))))
        val = [r for i, r in enumerate(records) if i % k == k - 1] or [records[-1]]
    else:
        return list(records), []
    val_names = {r.name for r in val}
    train = [r for r in records if r.name not in val_names]
    if not train:
        raise ValueError("The holdout would leave no trajectory for training")
    return train, val


def rotation_angles_deg(c2w: np.ndarray) -> np.ndarray:
    """[P3DCV-CURRICULUM] Pairwise rotation angles (degrees) between cameras, [n, n]."""
    rot = c2w[:, :3, :3].astype(np.float64)
    rel_trace = np.einsum("aji,bjk->abik", rot, rot).trace(axis1=2, axis2=3)
    return np.degrees(np.arccos(np.clip((rel_trace - 1.0) * 0.5, -1.0, 1.0)))


class TartanAirDataset(Dataset):
    """PyTorch dataset for TartanAir V2 trajectories (pinhole or fisheye).

    Reads directly from zipped `image_<camera>.zip` archives so archives can stay
    packed on the cluster. Also accepts a directory of archives, an unpacked
    trajectory tree, or a text manifest listing paths.
    """

    def __init__(
        self,
        dataset_path: str,
        *,
        image_size: int = 256,
        patch_size: int = 16,
        num_views: int = 10,
        num_input_views: int = 5,
        view_selector: Optional[Dict[str, Any]] = None,
        camera_name: Optional[str] = None,
        center_crop: bool = True,
        random_shuffle: bool = False,
        max_resample_tries: int = 100,
        normalize_intrinsics: bool = True,
        data_repeat: int = 1,
        is_eval: bool = False,
        trajectories: Optional[Sequence[str]] = None,
        curriculum: Optional[Sequence[Dict[str, Any]]] = None,
        holdout_trajectories: Optional[Sequence[str]] = None,
        holdout_fraction: float = 0.0,
        holdout_role: Optional[str] = None,
        eval_seed: int = 0,
        test_trajectories: Optional[Sequence[str]] = None,
        zoom: Optional[Sequence[float]] = None,
    ) -> None:
        self.dataset_path = os.path.abspath(os.path.expanduser(dataset_path))
        self.camera_name = camera_name
        self.trajectories = _discover_trajectories(self.dataset_path, camera_name=camera_name)
        # [P3DCV-OVERFIT] keep only the listed trajectories, matched against the
        # last part of the record name (e.g. "P000") or the whole name.
        if trajectories:
            wanted = {str(t) for t in trajectories}
            self.trajectories = [
                r for r in self.trajectories if r.name in wanted or r.name.rsplit("/", 1)[-1] in wanted
            ]
            if not self.trajectories:
                raise ValueError(f"None of the trajectories {sorted(wanted)} found under {self.dataset_path}")
        # [P3DCV-TEST] test trajectories (names, "P00x" or whole environments) are
        # never trained on and never validated on: holdout_role "test" keeps only
        # them, every other role drops them first.
        if test_trajectories:
            is_test = [_name_matches(r.name, test_trajectories) for r in self.trajectories]
            if holdout_role == "test":
                self.trajectories = [r for r, t in zip(self.trajectories, is_test) if t]
                if not self.trajectories:
                    raise ValueError(f"No trajectory matches test_trajectories={list(test_trajectories)}")
            else:
                self.trajectories = [r for r, t in zip(self.trajectories, is_test) if not t]
        elif holdout_role == "test":
            raise ValueError("The test split needs dataset.test_trajectories")
        # [P3DCV-CURRICULUM] held-out validation trajectories: holdout_role "train"
        # drops them, "val" keeps only them, None ignores the holdout.
        if holdout_role is not None and holdout_role != "test":
            train_records, val_records = split_holdout(self.trajectories, holdout_trajectories, holdout_fraction)
            if holdout_role == "train":
                self.trajectories = train_records
            elif holdout_role == "val":
                if not val_records:
                    raise ValueError("Validation needs dataset.holdout_trajectories or dataset.holdout_fraction")
                self.trajectories = val_records
            else:
                raise ValueError(f"holdout_role must be train, val or None, got {holdout_role!r}")
        # [P3DCV-CURRICULUM] stages: the stage whose from_step is the largest one <= the
        # current iteration overrides view_selector keys (and "zoom").
        self.curriculum = sorted((dict(s) for s in (curriculum or [])), key=lambda s: int(s.get("from_step", 0)))
        self.zoom = tuple(float(z) for z in zoom) if zoom else None
        self.eval_seed = int(eval_seed)

        self.image_size = int(image_size)
        self.patch_size = int(patch_size)
        self.num_views = int(num_views)
        self.num_input_views = int(num_input_views)
        self.view_selector = dict(view_selector or {"type": "two_frame", "min_frame_dist": 16, "max_frame_dist": 48})
        self.center_crop = bool(center_crop)
        self.random_shuffle = bool(random_shuffle)
        self.max_resample_tries = max(1, int(max_resample_tries))
        self.normalize_intrinsics = bool(normalize_intrinsics)
        self.data_repeat = max(1, int(data_repeat))
        self.is_eval = bool(is_eval)
        self.current_iteration = 0

        # Open ZipFile handles lazily per worker process (ZipFile is not fork/pickle safe).
        self._zip_cache: Dict[Tuple[int, str], zipfile.ZipFile] = {}
        self._pose_cache: Dict[int, np.ndarray] = {}

    def __len__(self) -> int:
        return len(self.trajectories) * self.data_repeat

    def update_iteration(self, iteration: int) -> None:
        self.current_iteration = int(iteration)

    def current_stage(self) -> Tuple[int, Dict[str, Any]]:
        """[P3DCV-CURRICULUM] (stage index, view selector of that stage incl. "zoom")."""
        selector = dict(self.view_selector)
        if self.zoom is not None:
            selector["zoom"] = self.zoom
        stage_idx = -1
        for i, stage in enumerate(self.curriculum):
            if int(stage.get("from_step", 0)) <= self.current_iteration:
                stage_idx = i
        if stage_idx >= 0:
            selector.update({k: v for k, v in self.curriculum[stage_idx].items() if k != "from_step"})
        return stage_idx, selector

    def _get_zip(self, archive_path: str) -> zipfile.ZipFile:
        key = (os.getpid(), archive_path)
        zf = self._zip_cache.get(key)
        if zf is None:
            zf = zipfile.ZipFile(archive_path, "r")
            self._zip_cache[key] = zf
        return zf

    def _load_poses(self, traj_idx: int) -> np.ndarray:
        cached = self._pose_cache.get(traj_idx)
        if cached is not None:
            return cached

        record = self.trajectories[traj_idx]
        if record.pose_entry is None:
            c2w = np.broadcast_to(
                np.eye(4, dtype=np.float32), (len(record.frame_entries), 4, 4)
            ).copy()
        elif record.archive_path is not None:
            raw = self._get_zip(record.archive_path).read(record.pose_entry)
            poses = np.loadtxt(io.BytesIO(raw)).reshape(-1, 7)
            c2w = _ned_poses_to_c2w(poses)
        else:
            poses = np.loadtxt(record.pose_entry).reshape(-1, 7)
            c2w = _ned_poses_to_c2w(poses)

        self._pose_cache[traj_idx] = c2w
        return c2w

    def _load_image_and_intrinsics(
        self, record: _TrajectoryRecord, frame_idx: int, zoom: float = 1.0
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        entry = record.frame_entries[frame_idx]
        if record.archive_path is not None:
            raw = self._get_zip(record.archive_path).read(entry)
            image = Image.open(io.BytesIO(raw)).convert("RGB")
        else:
            image = Image.open(entry).convert("RGB")

        width, height = image.size
        if self._entry_is_fisheye(entry):
            # [P3DCV-KB] true fisheye intrinsics (equidistant, see TARTANAIR_FISHEYE_FOV_DEG)
            fx = fy = width / math.radians(TARTANAIR_FISHEYE_FOV_DEG)
            cx = width * 0.5
            cy = height * 0.5
        else:
            # TartanAir-V2 pinhole (90 deg FoV): fx = fy = W/2, cx = W/2, cy = H/2.
            fx = width * 0.5
            fy = height * 0.5
            cx = width * 0.5
            cy = height * 0.5

        if height < width:
            resize_y = self.image_size
            resize_x = int(width * (self.image_size / height))
        else:
            resize_x = self.image_size
            resize_y = int(height * (self.image_size / width))
        resize_x = max(self.patch_size, (resize_x // self.patch_size) * self.patch_size)
        resize_y = max(self.patch_size, (resize_y // self.patch_size) * self.patch_size)

        scale_x = resize_x / width
        scale_y = resize_y / height
        image = image.resize((resize_x, resize_y), Image.Resampling.LANCZOS)
        fx *= scale_x
        fy *= scale_y
        cx *= scale_x
        cy *= scale_y
        width, height = image.size

        if self.center_crop and width != height:
            crop_size = min(width, height)
            left = (width - crop_size) // 2
            top = (height - crop_size) // 2
            image = image.crop((left, top, left + crop_size, top + crop_size))
            cx -= left
            cy -= top

        # [P3DCV-CURRICULUM] zoom < 1: keep the central zoom * size square and resize
        # it back. A different camera (smaller FOV, f / zoom) from the same image:
        # equidistant stays equidistant (k = 0), pinhole stays pinhole.
        if zoom < 1.0:
            width, height = image.size
            crop_w = max(self.patch_size, int(round(width * zoom)))
            crop_h = max(self.patch_size, int(round(height * zoom)))
            left = (width - crop_w) // 2
            top = (height - crop_h) // 2
            image = image.crop((left, top, left + crop_w, top + crop_h))
            image = image.resize((width, height), Image.Resampling.LANCZOS)
            sx, sy = width / crop_w, height / crop_h
            fx, fy = fx * sx, fy * sy
            cx, cy = (cx - left) * sx, (cy - top) * sy

        if self.normalize_intrinsics:
            intr = torch.tensor(
                [fx / self.image_size, fy / self.image_size, cx / self.image_size, cy / self.image_size],
                dtype=torch.float32,
            )
        else:
            intr = torch.tensor([fx, fy, cx, cy], dtype=torch.float32)

        array = np.asarray(image, dtype=np.float32) / 255.0
        tensor = torch.from_numpy(array).permute(2, 0, 1).contiguous()
        return tensor, intr

    def _entry_is_fisheye(self, entry: str) -> bool:
        """[P3DCV-KB] Fisheye if the camera name contains "fish": the configured
        camera_name, else the image folder of the frame (image_<camera>/...)."""
        camera = self.camera_name or Path(entry).parent.name.removeprefix("image_")
        return "fish" in camera

    def _select_views(self, num_frames: int, traj_idx: Optional[int] = None, rng=None) -> List[int]:
        if num_frames < self.num_views:
            return []

        selector_type = str(self.view_selector.get("type", "two_frame"))
        if self.curriculum or selector_type == "angle":
            _, selector = self.current_stage()
            selector_type = str(selector.get("type", selector_type))
            if selector_type == "angle":
                return self._select_angle(num_frames, traj_idx, selector, rng or random)
        if selector_type == "fixed":
            # [P3DCV-OVERFIT] always the same frames: num_views evenly spaced in
            # [start, start + frame_dist], for overfitting one sequence.
            start = int(self.view_selector.get("start", 0))
            span = int(self.view_selector.get("frame_dist", self.num_views - 1))
            end = min(start + max(span, self.num_views - 1), num_frames - 1)
            start = max(0, end - max(span, self.num_views - 1))
            return np.linspace(start, end, self.num_views).round().astype(int).tolist()

        if selector_type == "uniform":
            return np.linspace(0, num_frames - 1, self.num_views, dtype=int).tolist()

        if selector_type == "random":
            indices = sorted(random.sample(range(num_frames), self.num_views))
            if self.random_shuffle:
                random.shuffle(indices)
            return indices

        if selector_type == "two_frame":
            return self._select_two_frame(num_frames)

        raise ValueError(f"Unsupported view_selector.type for TartanAir: {selector_type!r}")

    def _select_angle(self, num_frames: int, traj_idx: int, sel: Dict[str, Any], rng) -> List[int]:
        """[P3DCV-CURRICULUM] num_views frames from a window of min..max_frame_dist
        frames whose largest pairwise rotation angle lies in [min_angle_deg,
        max_angle_deg]. The window end is pulled in (down to num_views - 1 frames)
        until the angle fits. If no window fits after `tries` attempts, the window
        closest to the range is used (largest pairwise angle nearest to
        [min_angle_deg, max_angle_deg]), unless `strict: true`, which returns [] so
        that __getitem__ tries another trajectory."""
        n_views = self.num_views
        min_fd = max(n_views - 1, int(sel.get("min_frame_dist", n_views - 1)))
        max_fd = min(max(min_fd, int(sel.get("max_frame_dist", min_fd))), num_frames - 1)
        if max_fd < n_views - 1:
            return []
        min_fd = min(min_fd, max_fd)
        max_angle = float(sel.get("max_angle_deg", 180.0))
        min_angle = float(sel.get("min_angle_deg", 0.0))
        c2w = self._load_poses(traj_idx)
        best = None  # (violation in degrees, start, end offset)
        for _ in range(int(sel.get("tries", 10))):
            frame_dist = rng.randint(min_fd, max_fd)
            start = rng.randint(0, num_frames - 1 - frame_dist)
            ang = rotation_angles_deg(c2w[start : start + frame_dist + 1])
            # running max of the pairwise angle of the window [start, start + e]
            running = np.maximum.accumulate(np.tril(ang).max(axis=1))
            ends = [e for e in range(n_views - 1, len(ang)) if min_angle <= running[e] <= max_angle]
            if ends:
                return self._window_indices(start, start + ends[-1], rng)
            violation = np.maximum(running[n_views - 1 :] - max_angle, min_angle - running[n_views - 1 :])
            e = int(np.argmin(violation))
            if best is None or violation[e] < best[0]:
                best = (float(violation[e]), start, e + n_views - 1)
        # Random windows missed (fast camera motion, e.g. Data_hard): search every
        # start for the shortest window (num_views consecutive frames) that fits,
        # pick one at random and extend it as far as the angle allows.
        tight = self._tight_window_angles(traj_idx)
        ok = np.flatnonzero((tight >= min_angle) & (tight <= max_angle)) if len(tight) else []
        if len(ok):
            start = int(ok[rng.randrange(len(ok))])
            stop = min(num_frames - 1, start + max_fd)
            ang = rotation_angles_deg(c2w[start : stop + 1])
            running = np.maximum.accumulate(np.tril(ang).max(axis=1))
            ends = [e for e in range(n_views - 1, len(ang)) if min_angle <= running[e] <= max_angle]
            return self._window_indices(start, start + ends[-1], rng)
        if bool(sel.get("strict", False)):
            return []
        if len(tight):  # nothing fits anywhere: the closest shortest window
            violation = np.maximum(tight - max_angle, min_angle - tight)
            close = np.flatnonzero(violation <= violation.min() + 1e-6)
            start = int(close[rng.randrange(len(close))])
            return self._window_indices(start, start + n_views - 1, rng)
        return [] if best is None else self._window_indices(best[1], best[1] + best[2], rng)

    def _tight_window_angles(self, traj_idx: int) -> np.ndarray:
        """[P3DCV-CURRICULUM] For every start frame, the largest pairwise rotation
        angle of the num_views consecutive frames from there (cached per trajectory)."""
        cache = self.__dict__.setdefault("_tight_cache", {})
        if traj_idx not in cache:
            c2w = self._load_poses(traj_idx)
            n, k = len(c2w), self.num_views
            cache[traj_idx] = np.array(
                [rotation_angles_deg(c2w[s : s + k]).max() for s in range(max(0, n - k + 1))], dtype=np.float32
            )
        return cache[traj_idx]

    def _window_indices(self, start: int, end: int, rng) -> List[int]:
        middle = sorted(rng.sample(range(start + 1, end), self.num_views - 2))
        indices = [start, *middle, end]
        if self.random_shuffle:
            rng.shuffle(indices)
        return indices

    def _select_two_frame(self, num_frames: int) -> List[int]:
        use_curriculum = bool(self.view_selector.get("use_curriculum", False))
        if use_curriculum:
            max_iter = max(1, int(self.view_selector.get("curriculum_iter", 30000)))
            progress = min(self.current_iteration / max_iter, 1.0)
            final_min = float(self.view_selector.get("min_frame_dist", 10))
            final_max = float(self.view_selector.get("max_frame_dist", final_min))
            start_min = float(self.view_selector.get("curriculum_start_min_frame_dist", final_min))
            start_max = float(self.view_selector.get("curriculum_start_max_frame_dist", final_max))
            min_dist = int(start_min + (final_min - start_min) * progress)
            max_dist = int(start_max + (final_max - start_max) * progress)
        else:
            min_dist = int(self.view_selector.get("min_frame_dist", 10))
            max_dist = int(self.view_selector.get("max_frame_dist", min_dist))

        min_dist = max(self.num_views - 1, min_dist)
        max_dist = max(min_dist, max_dist)

        if self.is_eval:
            span = min(max_dist, num_frames - 1)
            return np.linspace(0, span, self.num_views, dtype=int).tolist()

        clamped_max = min(max_dist, num_frames - 1)
        clamped_min = min(min_dist, clamped_max)
        frame_dist = random.randint(clamped_min, clamped_max)
        if frame_dist < self.num_views - 1:
            return []

        start = random.randint(0, num_frames - frame_dist - 1)
        end = start + frame_dist
        middle_count = self.num_views - 2
        middle = sorted(random.sample(range(start + 1, end), middle_count))
        indices = [start, *middle, end]
        if self.random_shuffle:
            random.shuffle(indices)
        return indices

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        # [P3DCV-CURRICULUM] evaluation / validation: a generator seeded by the
        # index, so every sample is the same each time it is drawn.
        rng = random.Random(self.eval_seed * 1_000_003 + int(index)) if self.is_eval else random
        zoom_range = self.current_stage()[1].get("zoom") if (self.curriculum or self.zoom) else None
        if zoom_range is None:
            zoom = 1.0
        elif isinstance(zoom_range, (int, float)):
            zoom = float(zoom_range)
        else:
            zoom = rng.uniform(float(zoom_range[0]), float(zoom_range[1]))
        zoom = min(max(zoom, 0.1), 1.0)
        for attempt in range(self.max_resample_tries):
            traj_idx = (
                index % len(self.trajectories)
                if attempt == 0
                else rng.randrange(len(self.trajectories))
            )
            record = self.trajectories[traj_idx]
            indices = self._select_views(len(record.frame_entries), traj_idx, rng)
            if len(indices) < self.num_views:
                continue

            poses = self._load_poses(traj_idx)
            images: List[torch.Tensor] = []
            intrinsics: List[torch.Tensor] = []
            c2ws: List[torch.Tensor] = []

            for frame_idx in indices:
                img, intr = self._load_image_and_intrinsics(record, frame_idx, zoom)
                images.append(img)
                intrinsics.append(intr)
                c2ws.append(torch.from_numpy(poses[frame_idx]).float())

            image_indices = torch.tensor(indices, dtype=torch.long).unsqueeze(-1)
            scene_indices = torch.full_like(image_indices, traj_idx)
            # [P3DCV-KB] ground-truth camera model, for evaluation and logging only
            # (never fed to the model): KB coefficients (zeros = equidistant for
            # the fisheye, unused for pinhole) and the camera family.
            is_fish = self._entry_is_fisheye(record.frame_entries[indices[0]])
            return {
                "image": torch.stack(images, dim=0),
                "fxfycxcy": torch.stack(intrinsics, dim=0),
                "c2w": torch.stack(c2ws, dim=0),
                "index": torch.cat([image_indices, scene_indices], dim=-1),
                "gt_radial_coeffs": torch.zeros(len(indices), 4, dtype=torch.float32),
                "camera_family": torch.tensor(
                    CAMERA_FAMILY_KB if is_fish else CAMERA_FAMILY_PINHOLE, dtype=torch.long
                ),
            }

        raise RuntimeError(
            f"Could not sample {self.num_views} views after {self.max_resample_tries} tries"
        )

    def __getstate__(self) -> Dict[str, Any]:
        state = self.__dict__.copy()
        state["_zip_cache"] = {}
        return state
