"""[P3DCV-VIDEO] CPU tests of the unannotated video-frames source.

    python -m pytest tests/test_video_frames.py -q
"""

from __future__ import annotations

import io
import json
import math
import zipfile

import numpy as np
import torch
from PIL import Image

from training.cameras import Camera, camera_fields
from training.mixed_dataset import MixedDataset
from training.video_frames_dataset import VideoFramesDataset, border_black_mask


def _fisheye_frame(i, size=320, gray=False):
    rng = np.random.default_rng(i)
    img = (rng.random((size, size + 40, 3)) * 255).astype(np.uint8)
    yy, xx = np.mgrid[:size, : size + 40]
    outside = (xx - (size + 40) / 2) ** 2 + (yy - size / 2) ** 2 > (0.48 * size) ** 2
    img[outside] = 0
    return Image.fromarray(img[..., 0] if gray else img)


def _make_data(root, n=60):
    seq_dir = root / "tumvi" / "room1"
    seq_dir.mkdir(parents=True)
    for i in range(n):
        _fisheye_frame(i, gray=True).save(seq_dir / f"{i:05d}.png")
    (seq_dir / "camera.json").write_text(json.dumps({"model": "fisheye", "fov_deg": 195}))
    with zipfile.ZipFile(root / "tumvi" / "corridor1.zip", "w") as zf:
        for i in range(n):
            buf = io.BytesIO()
            _fisheye_frame(100 + i).save(buf, format="JPEG")
            zf.writestr(f"cam0/{i:05d}.jpg", buf.getvalue())


def test_samples_fields_and_masks(tmp_path):
    _make_data(tmp_path)
    ds = VideoFramesDataset(str(tmp_path), image_size=64, num_views=10, data_repeat=3)
    assert len(ds.sequences) == 2 and len(ds) == 6
    names = {s.name for s in ds.sequences}
    assert names == {"tumvi/room1", "tumvi/corridor1"}
    for i in range(2):
        s = ds[i]
        assert s["image"].shape == (10, 3, 64, 64)
        assert s["data_mask"].shape == (10, 1, 64, 64)
        # the black corners are masked, the centre is not
        assert float(s["data_mask"][0, 0, 0, 0]) == 0.0 and float(s["data_mask"][0, 0, 32, 32]) == 1.0
        idx = [int(x) for x in s["frames"].split(",")]
        assert idx == sorted(idx) and 9 <= idx[-1] - idx[0] <= 45
    by_name = {ds[i]["trajectory"]: ds[i] for i in range(2)}
    assert int(by_name["tumvi/room1"]["has_gt_camera"]) == 1
    assert abs(float(by_name["tumvi/room1"]["camera_fov_deg"]) - 195) < 1e-4
    assert int(by_name["tumvi/corridor1"]["has_gt_camera"]) == 0
    assert math.isnan(float(by_name["tumvi/corridor1"]["camera_fov_deg"]))


def test_deterministic_val(tmp_path):
    _make_data(tmp_path)
    ds = VideoFramesDataset(str(tmp_path), image_size=32, split="val")
    assert ds[1]["frames"] == ds[1]["frames"]


class _Group(torch.utils.data.Dataset):
    """A group-loader-like source (known camera, no has_gt_* fields)."""

    def __len__(self):
        return 4

    def __getitem__(self, i):
        v = 10
        return {
            "image": torch.rand(v, 3, 32, 32), "c2w": torch.eye(4).repeat(v, 1, 1),
            "index": torch.zeros(v, 2, dtype=torch.long), "data_mask": torch.ones(v, 1, 32, 32),
            **camera_fields(Camera("pinhole", 90.0), v),
            "sample_id": "x", "source": "tartanair_front", "environment": "e", "trajectory": "t",
            "camera_id": "c", "frames": "0",
        }


def test_mixes_with_group_sources(tmp_path):
    _make_data(tmp_path)
    video = VideoFramesDataset(str(tmp_path), image_size=32)
    mixed = MixedDataset({"group": _Group(), "video": video}, {"group": 1.0, "video": 1.0})
    seen = set()
    for i in range(12):
        s = mixed[i]
        seen.add(s["source"])
        assert "has_gt_camera" in s and "has_gt_pose" in s
    assert seen == {"tartanair_front", "video"}
    batch = torch.utils.data.default_collate([mixed[i] for i in range(4)])
    assert batch["image"].shape[0] == 4


def test_border_mask_keeps_dark_interior():
    img = torch.ones(3, 16, 16)
    img[:, :, :3] = 0.0           # black border strip -> masked
    img[:, 7:9, 7:9] = 0.0        # black interior blob -> kept
    m = border_black_mask(img)
    assert float(m[0, 5, 0]) == 0.0 and float(m[0, 8, 8]) == 1.0
