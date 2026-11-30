from __future__ import annotations

import io
import os
import random
import sys
import zipfile
import zlib
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset

from training.camera_augmentation import (
    DEFAULT_PER_VIEW_FRACTION,
    DEFAULT_SUPERSAMPLE,
    FISH_SIZE,
    normalize_mix,
    remap_views,
    sample_camera,
)

READ_ERRORS = (OSError, zipfile.BadZipFile, zlib.error, ValueError)
"""What a damaged read of one frame looks like from here.

`OSError` is the one actually seen, "broken data stream when reading image file" out of PIL when a
zip member arrives short. The others are the neighbouring ways the same torn read can surface: the
zip layer noticing the damage first (`BadZipFile`), the decompressor noticing it (`zlib.error`), or
PIL rejecting the header of a stream that lost its beginning (`ValueError`). Deliberately a closed
list and not `Exception`: a bug in this file has to keep crashing the run instead of quietly
turning into a substituted frame.
"""

READ_ATTEMPTS = 3
"""Reads of ONE frame before its neighbours are tried. Each one reopens the archive, see _drop_zip."""

NEIGHBOUR_FRAMES = 2
"""How far to look on each side for a stand in. Two frames of TartanAir are a fraction of a second."""


class _FrameReadError(RuntimeError):
    """One frame and its neighbours stayed unreadable. Raised so __getitem__ can draw another sample."""

    def __init__(self, trajectory: str, frame_idx: int) -> None:
        super().__init__(f"could not read frame {frame_idx} of {trajectory}")
        self.trajectory = trajectory
        self.frame_idx = frame_idx


# TartanAir NED body axes (x forward, y right, z down) -> OpenCV camera axes (x right, y down, z forward).
_R_CV_FROM_NED = np.array(
    [[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]],
    dtype=np.float64,
)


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
        camera_augmentation: bool = False,
        camera_aug_mix: Optional[Dict[str, float]] = None,
        camera_aug_supersample: int = DEFAULT_SUPERSAMPLE,
        camera_aug_per_view_fraction: float = DEFAULT_PER_VIEW_FRACTION,
        gs_per_pixel_sqrt: int = 1,
    ) -> None:
        self.dataset_path = os.path.abspath(os.path.expanduser(dataset_path))
        self.camera_name = camera_name

        # Camera augmentation: draw a camera and resample the views of a sample to it. Only lcam_fish
        # can feed it, because only its 195 degree equidistant projection covers every camera we want
        # to draw. Checked before the trajectories are discovered, so a wrong camera_name fails with
        # this message rather than with an empty dataset.
        #
        # camera_aug_per_view_fraction is the share of samples whose views each get their own camera
        # instead of sharing one; zero reproduces the loader from before per view cameras existed,
        # extras and random stream included, see _augmented_views.
        self.camera_augmentation = bool(camera_augmentation)
        self.camera_aug_supersample = max(1, int(camera_aug_supersample))
        self.camera_aug_mix = normalize_mix(camera_aug_mix) if self.camera_augmentation else None
        self.camera_aug_per_view_fraction = float(camera_aug_per_view_fraction)
        # model.gs_per_pixel_sqrt = u makes the model render and take its loss at u times the token
        # resolution, so it needs a real image of that size next to the one the tokenizer reads.
        # Both paths resample it from the stored frame, the augmented one through its remap and the
        # plain one through a second LANCZOS resize, so that image is genuine data and never an
        # upsampled small one, which is the whole reason the sharper head can be measured at all.
        self.gs_per_pixel_sqrt = max(1, int(gs_per_pixel_sqrt))
        if not 0.0 <= self.camera_aug_per_view_fraction <= 1.0:
            raise ValueError(
                "dataset.camera_aug_per_view_fraction is a share between 0 and 1, got "
                f"{camera_aug_per_view_fraction!r}"
            )
        if self.camera_augmentation and "fish" not in str(self.camera_name or ""):
            raise ValueError(
                "dataset.camera_augmentation needs a fisheye source, set dataset.camera_name to "
                f"lcam_fish (got {self.camera_name!r})"
            )

        self.trajectories = _discover_trajectories(self.dataset_path, camera_name=camera_name)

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
        # Damaged frame reads seen in THIS process, see _report_read_problem. Per worker, because a
        # data loader worker has no way back to the main process; the count goes into every message
        # so the job log carries the total.
        self._read_problems = 0

    def __len__(self) -> int:
        return len(self.trajectories) * self.data_repeat

    def update_iteration(self, iteration: int) -> None:
        self.current_iteration = int(iteration)

    def _get_zip(self, archive_path: str) -> zipfile.ZipFile:
        key = (os.getpid(), archive_path)
        zf = self._zip_cache.get(key)
        if zf is None:
            zf = zipfile.ZipFile(archive_path, "r")
            self._zip_cache[key] = zf
        return zf

    def _drop_zip(self, archive_path: Optional[str]) -> None:
        """Forget the cached archive handle, so the next read reopens the file.

        This is the half of the retry that can actually help. A frame read over a network file
        system can come back short, and then the bytes in hand are damaged while the file is fine;
        decoding the same bytes again would fail the same way for ever. Reopening the archive makes
        the retry a fresh read all the way down to the file system.
        """
        if archive_path is None:
            return
        zf = self._zip_cache.pop((os.getpid(), archive_path), None)
        if zf is not None:
            try:
                zf.close()
            except OSError:
                pass  # the handle is being thrown away either way

    def _report_read_problem(self, message: str) -> None:
        """Count a damaged read and say so on stderr, once per occurrence.

        Loud and countable on purpose. A worker that silently swapped frames would turn a genuinely
        broken archive into a slow drip of wrong data that no metric would ever point at, so every
        occurrence is printed with its path and its frame, and the running count per worker process
        goes with it: `grep -c` on the job log is then the number of events.
        """
        self._read_problems += 1
        print(
            f"[tartanair] damaged read #{self._read_problems} in worker {os.getpid()}: {message}",
            file=sys.stderr,
            flush=True,
        )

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

    def _decode_image(self, record: _TrajectoryRecord, frame_idx: int) -> Image.Image:
        """One frame, read and decoded once, with no safety net. Raises on a damaged read."""
        entry = record.frame_entries[frame_idx]
        if record.archive_path is not None:
            raw = self._get_zip(record.archive_path).read(entry)
            return Image.open(io.BytesIO(raw)).convert("RGB")
        return Image.open(entry).convert("RGB")

    def _candidate_frames(
        self, record: _TrajectoryRecord, frame_idx: int, avoid: Sequence[int]
    ) -> List[int]:
        """The frame itself first, then its nearest neighbours in the same trajectory.

        Neighbours are the substitution of last resort, and they are the right one: consecutive
        TartanAir frames are a fraction of a second apart, so a neighbour sees nearly the same
        scene, and its pose and intrinsics are its own and correct. Frames already chosen for this
        sample are skipped so a substitution does not turn two views into one.
        """
        last = len(record.frame_entries) - 1
        taken = {index for index in avoid if index != frame_idx}
        candidates = [frame_idx]
        for step in range(1, NEIGHBOUR_FRAMES + 1):
            for neighbour in (frame_idx + step, frame_idx - step):
                if 0 <= neighbour <= last and neighbour not in taken:
                    candidates.append(neighbour)
        return candidates

    def _open_image(
        self, record: _TrajectoryRecord, frame_idx: int, avoid: Sequence[int] = ()
    ) -> Tuple[Image.Image, int]:
        """One frame and the index it really came from, surviving a damaged read.

        TartanAir lives on a network file system here, and a single frame read can come back torn:
        a run of 9600 steps died on one `OSError: broken data stream` after roughly 190 000 frames
        had been read from archives that are fine before and after. A training run must not end that
        way, so a torn read is retried from a freshly opened archive, and only if the frame stays
        unreadable does a neighbour stand in for it.

        The caller gets the index that was actually loaded, and it is the caller's job to take the
        pose and the intrinsics from THAT frame. Nothing here guesses: a substituted frame is a
        different moment in the trajectory, and pairing it with the pose of the frame that failed
        would be a silent geometry error, which is worse than the crash this is replacing.
        """
        problems: List[str] = []
        for candidate in self._candidate_frames(record, frame_idx, avoid):
            for attempt in range(1, READ_ATTEMPTS + 1):
                try:
                    image = self._decode_image(record, candidate)
                except READ_ERRORS as error:
                    problems.append(
                        f"{record.name} frame {candidate} "
                        f"({record.frame_entries[candidate]}), attempt {attempt}: {error!r}"
                    )
                    # Fresh handle, so the next attempt reads the bytes again instead of decoding
                    # the same damaged ones.
                    self._drop_zip(record.archive_path)
                    continue
                if problems:
                    what = (
                        "a retry of the same frame worked"
                        if candidate == frame_idx
                        else f"frame {candidate} STANDS IN for frame {frame_idx}"
                    )
                    self._report_read_problem(f"{what}; " + " | ".join(problems))
                return image, candidate
        self._report_read_problem(
            f"frame {frame_idx} of {record.name} and {NEIGHBOUR_FRAMES} neighbours stayed "
            f"unreadable after {READ_ATTEMPTS} attempts each; " + " | ".join(problems)
        )
        raise _FrameReadError(record.name, frame_idx)

    def _load_native_image(
        self, record: _TrajectoryRecord, frame_idx: int, avoid: Sequence[int] = ()
    ) -> Tuple[np.ndarray, int]:
        """One frame at its stored resolution, H x W x 3 uint8, and the index it came from.

        The camera augmentation resamples from the full 1000 x 1000 fisheye, so it must not go
        through the resize and crop of `_load_image_and_intrinsics`.
        """
        image, used = self._open_image(record, frame_idx, avoid)
        array = np.asarray(image, dtype=np.uint8)
        if array.shape[:2] != (FISH_SIZE, FISH_SIZE):
            raise ValueError(
                f"camera augmentation expects {FISH_SIZE} x {FISH_SIZE} lcam_fish frames, "
                f"got {array.shape[:2]} from {record.name}"
            )
        return array, used

    def _resize_crop_geometry(self, width: int, height: int) -> Tuple[int, int, int, int, int]:
        """Resize size and crop box of one source frame, in pixels of the `image_size` output.

        Pulled out of `_load_image_and_intrinsics` unchanged so the high resolution variant can be
        built as an exact multiple of it. Scaling THIS geometry by u, rather than running the same
        rounding again at u times the size, is what guarantees that the two outputs are the same
        crop of the same picture: the two roundings here are floors, and a second floor at a larger
        size does not always land on u times the first one.
        """
        if height < width:
            resize_y = self.image_size
            resize_x = int(width * (self.image_size / height))
        else:
            resize_x = self.image_size
            resize_y = int(height * (self.image_size / width))
        resize_x = max(self.patch_size, (resize_x // self.patch_size) * self.patch_size)
        resize_y = max(self.patch_size, (resize_y // self.patch_size) * self.patch_size)

        crop_size = min(resize_x, resize_y)
        left = (resize_x - crop_size) // 2
        top = (resize_y - crop_size) // 2
        return resize_x, resize_y, crop_size, left, top

    def _render_frame(
        self, image: Image.Image, geometry: Tuple[int, int, int, int, int], scale: int
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """One source frame resampled to `scale` times the configured size, plus its intrinsics.

        `scale` is 1 for the image the tokenizer reads and u for the high resolution one the
        rendering and the loss live at. The geometry is the same crop either way, so the two differ
        in sampling density and in nothing else, and the normalized intrinsics come out identical.
        Each resolution is an independent LANCZOS resample of the source rather than a box average
        of the finer one, which keeps the `scale = 1` image bit for bit the one every holdout number
        of this project was measured on.
        """
        resize_x, resize_y, crop_size, left, top = geometry
        resize_x, resize_y = resize_x * scale, resize_y * scale
        crop_size, left, top = crop_size * scale, left * scale, top * scale

        width, height = image.size
        # TartanAir-V2 pinhole (90 deg FoV): fx = fy = W/2, cx = W/2, cy = H/2.
        # Kept as nominal values for fisheye until a non-pinhole camera head is introduced.
        fx, fy = width * 0.5, height * 0.5
        cx, cy = width * 0.5, height * 0.5

        scale_x = resize_x / width
        scale_y = resize_y / height
        image = image.resize((resize_x, resize_y), Image.Resampling.LANCZOS)
        fx *= scale_x
        fy *= scale_y
        cx *= scale_x
        cy *= scale_y

        if self.center_crop and resize_x != resize_y:
            image = image.crop((left, top, left + crop_size, top + crop_size))
            cx -= left
            cy -= top

        size = self.image_size * scale
        if self.normalize_intrinsics:
            intr = torch.tensor([fx / size, fy / size, cx / size, cy / size], dtype=torch.float32)
        else:
            intr = torch.tensor([fx, fy, cx, cy], dtype=torch.float32)

        array = np.asarray(image, dtype=np.float32) / 255.0
        tensor = torch.from_numpy(array).permute(2, 0, 1).contiguous()
        return tensor, intr

    def _load_image_and_intrinsics(
        self, record: _TrajectoryRecord, frame_idx: int, avoid: Sequence[int] = ()
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], int]:
        """One frame at the configured size, and at u times it when the head asks for it.

        The high resolution frame is a genuine resample of the stored one, not an upsample of the
        output above it, so a run without the camera augmentation can be rendered and scored at the
        fine resolution too. That matters because every holdout number of this project comes from
        this path, and measuring the finer head there means changing one thing and not two.
        """
        image, used = self._open_image(record, frame_idx, avoid)
        geometry = self._resize_crop_geometry(*image.size)
        tensor, intr = self._render_frame(image, geometry, 1)
        if self.gs_per_pixel_sqrt == 1:
            return tensor, intr, None, used

        fine = self.image_size * self.gs_per_pixel_sqrt
        if fine > min(image.size):
            raise ValueError(
                f"model.gs_per_pixel_sqrt = {self.gs_per_pixel_sqrt} wants {fine} pixel frames and "
                f"{record.name} stores {image.size[0]} x {image.size[1]}; there is no real image at "
                "that size, and upsampling one would measure sharpness the data never had"
            )
        tensor_hr, intr_hr = self._render_frame(image, geometry, self.gs_per_pixel_sqrt)
        if self.normalize_intrinsics and not torch.allclose(intr, intr_hr, rtol=1e-6, atol=0.0):
            # Only reachable if the two resamplings stopped describing the same camera, which would
            # put the rendering and its target on different fields of view.
            raise RuntimeError(f"the two resolutions disagree about the camera: {intr} vs {intr_hr}")
        return tensor, intr, tensor_hr, used

    def _aug_truth(self, values: Sequence[Any], dtype: torch.dtype) -> torch.Tensor:
        """The true camera of a sample, as one value for the sample or one per view.

        Both shapes exist because `torch.utils.data.default_collate` stacks the samples of a batch
        and refuses a batch whose samples disagree in shape. A mixed batch therefore cannot decide
        per sample: the shape is a property of the run. While `camera_aug_per_view_fraction` is zero
        every sample has one camera and the field stays the scalar it has always been, which is what
        keeps that setting bit for bit the loader from before this feature; as soon as the fraction
        is positive every sample reports one value per view, repeating the shared camera for the
        samples that did not get one per view. `train.aug_stats` reads both.
        """
        if self.camera_aug_per_view_fraction > 0.0:
            return torch.tensor(list(values), dtype=dtype)
        return torch.tensor(values[0], dtype=dtype)

    def _augmented_views(
        self, record: _TrajectoryRecord, indices: Sequence[int]
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor], List[int]]:
        """Draw cameras and resample the views of this sample to them.

        With probability `camera_aug_per_view_fraction` every view of the sample gets its own camera,
        otherwise all views share one, which is the only thing this did before. The mixture is the
        point: a scene whose views share a lens is the case that must not get worse, and a scene
        whose views differ is the only case that gives a per view camera head anything to separate.

        The draw hangs off the `random` module, which the data loader seeds per worker and per epoch,
        so a fixed global seed reproduces the cameras exactly. The coin for the per view case is only
        tossed when the fraction is positive, so a fraction of zero leaves the random stream, and
        with it every drawn camera, exactly where it was before.

        With `gs_per_pixel_sqrt` above one the remap is run ONCE, at `image_size * u`, and the image
        the tokenizer reads is the box average of that one. Two separate remaps would be cleaner but
        cost five times the CPU per sample, and the loader is already the part that has to keep a GPU
        busy. The consequence is that the `image_size` output is no longer bit for bit the one a run
        with `u = 1` gets (that one averages a `image_size * supersample` intermediate, this one an
        `image_size * u * supersample` one); `tests/test_hires_head.py` measures the difference and
        it is far above 45 dB, so it is a rounding difference and not a different picture.

        Returns the images, the per view intrinsics and the extra batch fields `data_mask`,
        `aug_fov_true`, `aug_alpha_true` and `aug_model`, the last three shaped as `_aug_truth` says,
        plus `image_hr` and `data_mask_hr` once `u` is above one.
        """
        rng = np.random.default_rng(random.getrandbits(63))
        per_view = (
            self.camera_aug_per_view_fraction > 0.0
            and float(rng.random()) < self.camera_aug_per_view_fraction
        )
        # The frames, and the indices they really came from: a damaged read can put a neighbour in
        # the place of a frame, and the pose of the sample has to follow the picture, see _open_image.
        # `used` grows as it goes, so a second substitution in one sample cannot land on a frame the
        # first one already took.
        frames: List[np.ndarray] = []
        used: List[int] = []
        for position, frame_idx in enumerate(indices):
            array, actual = self._load_native_image(
                record, frame_idx, avoid=list(indices[position + 1 :]) + used
            )
            frames.append(array)
            used.append(actual)
        indices = used

        # The size the remap is run at. fx and cx of `remap_views` both scale with it, so dividing by
        # it gives the SAME normalized intrinsics for every size: one camera, two resolutions.
        u = self.gs_per_pixel_sqrt
        size = self.image_size * u

        if per_view:
            # One camera per view, so one remap per view. `remap_views` is reused per frame rather
            # than generalised, which keeps the shared path byte for byte the tested one.
            cameras = [sample_camera(rng, self.camera_aug_mix) for _ in indices]
            remapped = [
                remap_views([frame], camera, size, self.camera_aug_supersample)
                for frame, camera in zip(frames, cameras)
            ]
            images = torch.cat([item[0] for item in remapped], dim=0)
            data_mask = torch.cat([item[1] for item in remapped], dim=0)
            intr_px = torch.stack([item[2] for item in remapped], dim=0)            # [v, 4]
            intr = intr_px / size if self.normalize_intrinsics else intr_px
            intrinsics = intr.contiguous()
            alphas = [item[3] for item in remapped]
        else:
            camera = sample_camera(rng, self.camera_aug_mix)
            cameras = [camera] * len(indices)
            images, data_mask, intr_px, alpha_true = remap_views(
                frames, camera, size, self.camera_aug_supersample
            )
            intr = intr_px / size if self.normalize_intrinsics else intr_px
            intrinsics = intr[None].expand(len(indices), -1).contiguous()
            alphas = [alpha_true] * len(indices)

        extra = {
            "data_mask": data_mask,
            "aug_fov_true": self._aug_truth([float(c.fov_deg) for c in cameras], torch.float32),
            "aug_alpha_true": self._aug_truth([float(a) for a in alphas], torch.float32),
            "aug_model": self._aug_truth([c.code for c in cameras], torch.long),
        }
        if u > 1:
            # Keep the high resolution views for the renderer and the loss, and hand the tokenizer
            # the box average of them. avg_pool2d over an integer factor IS cv2.INTER_AREA, the
            # filter `_apply_remap` uses to come down from the supersampled intermediate, so the two
            # resolutions are the same picture and not two different resamplings of the source. The
            # mask threshold 0.999 is the one of `_apply_remap`: a pixel counts as data only if the
            # whole box it averages is data.
            extra["image_hr"] = images
            extra["data_mask_hr"] = data_mask
            images = F.avg_pool2d(images, u)
            data_mask = (F.avg_pool2d(data_mask, u) > 0.999).to(data_mask.dtype)
            extra["data_mask"] = data_mask
        return images, intrinsics, extra, list(indices)

    def _select_views(self, num_frames: int) -> List[int]:
        if num_frames < self.num_views:
            return []

        selector_type = str(self.view_selector.get("type", "two_frame"))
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
        for attempt in range(self.max_resample_tries):
            traj_idx = (
                index % len(self.trajectories)
                if attempt == 0
                else random.randrange(len(self.trajectories))
            )
            record = self.trajectories[traj_idx]
            indices = self._select_views(len(record.frame_entries))
            if len(indices) < self.num_views:
                continue

            # The images come FIRST, and the poses are read for the frames the images really came
            # from. A damaged read can put a neighbouring frame in the place of one that will not
            # load (see _open_image), and a pose taken from the frame that was asked for rather than
            # the one that arrived would be a silent geometry error: the picture would be a moment
            # the camera matrix does not describe, and nothing downstream could notice.
            extra: Dict[str, torch.Tensor] = {}
            try:
                if self.camera_augmentation:
                    stacked_images, stacked_intr, extra, indices = self._augmented_views(
                        record, indices
                    )
                else:
                    images: List[torch.Tensor] = []
                    intrinsics: List[torch.Tensor] = []
                    images_hr: List[torch.Tensor] = []
                    used: List[int] = []
                    for position, frame_idx in enumerate(indices):
                        img, intr, img_hr, actual = self._load_image_and_intrinsics(
                            record, frame_idx, avoid=list(indices[position + 1 :]) + used
                        )
                        images.append(img)
                        intrinsics.append(intr)
                        used.append(actual)
                        if img_hr is not None:
                            images_hr.append(img_hr)
                    indices = used
                    stacked_images = torch.stack(images, dim=0)
                    stacked_intr = torch.stack(intrinsics, dim=0)
                    if images_hr:
                        # No data_mask on this path, so no data_mask_hr either: every pixel of a
                        # stored frame is real image data and the corner masking has nothing to hide.
                        extra["image_hr"] = torch.stack(images_hr, dim=0)
            except _FrameReadError as error:
                # A frame and its neighbours all unreadable. _open_image has already said so on
                # stderr; drawing another sample beats killing a training run, and if the archive is
                # really broken then max_resample_tries of these end in the RuntimeError below.
                self._report_read_problem(f"giving up on this sample and drawing another: {error}")
                continue

            poses = self._load_poses(traj_idx)
            c2ws = [torch.from_numpy(poses[frame_idx]).float() for frame_idx in indices]
            image_indices = torch.tensor(indices, dtype=torch.long).unsqueeze(-1)
            scene_indices = torch.full_like(image_indices, traj_idx)

            return {
                "image": stacked_images,
                "fxfycxcy": stacked_intr,
                "c2w": torch.stack(c2ws, dim=0),
                "index": torch.cat([image_indices, scene_indices], dim=-1),
                **extra,
            }

        raise RuntimeError(
            f"Could not sample {self.num_views} views after {self.max_resample_tries} tries"
        )

    def __getstate__(self) -> Dict[str, Any]:
        state = self.__dict__.copy()
        state["_zip_cache"] = {}
        return state
