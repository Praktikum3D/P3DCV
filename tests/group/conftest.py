"""Fixtures of the group loader / test tests: a tiny fake TartanAir tree on disk, CPU only."""

from __future__ import annotations

import io
import math
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SOURCE_SIZE = 200
FRAMES = 12


def _frame(seed: int, camera: str) -> np.ndarray:
    rng = np.random.default_rng(seed)
    image = rng.integers(20, 235, size=(SOURCE_SIZE, SOURCE_SIZE, 3), dtype=np.uint8)
    if "fish" in camera:
        c = (np.arange(SOURCE_SIZE) + 0.5 - SOURCE_SIZE / 2) / (SOURCE_SIZE / 2)
        yy, xx = np.meshgrid(c, c, indexing="ij")
        image[np.hypot(xx, yy) > 1.0] = 0
    return image


def _poses(n: int) -> str:
    lines = []
    for i in range(n):
        lines.append(f"{0.1 * i} {0.02 * i} 0 0 0 {math.sin(0.02 * i):.6f} {math.cos(0.02 * i):.6f}")
    return "\n".join(lines) + "\n"


def make_archive(root: Path, environment: str, camera: str = "lcam_fish", trajectories=("P000", "P001")) -> Path:
    archive = root / environment / "Data_hard" / f"image_{camera}.zip"
    archive.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive, "w") as zf:
        for t, traj in enumerate(trajectories):
            for i in range(FRAMES):
                buf = io.BytesIO()
                Image.fromarray(_frame(hash((environment, traj, i, camera)) % 10_000, camera)).save(buf, format="PNG")
                zf.writestr(f"{environment}/Data_hard/{traj}/image_{camera}/{i:06d}_{camera}_image.png", buf.getvalue())
            zf.writestr(f"{environment}/Data_hard/{traj}/pose_lcam_front.txt", _poses(FRAMES))
    return archive


ENVIRONMENTS = {"HongKong": "val", "AmericanDiner": "test", "RetroOffice": "train", "Kitchen": "train"}


@pytest.fixture(scope="session")
def tartanair_root(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("tartanair")
    for env in ENVIRONMENTS:
        make_archive(root, env, "lcam_fish")
        make_archive(root, env, "lcam_front")
    return root


@pytest.fixture(scope="session")
def split_file(tmp_path_factory) -> str:
    path = tmp_path_factory.mktemp("splits") / "split.yaml"
    path.write_text(
        "name: fake\n"
        "tartanair:\n  val: [HongKong, Office]\n  test: [AmericanDiner]\n"
        "dl3dv: {val: 3, test: 2, seed: 0}\n"
    )
    return str(path)
