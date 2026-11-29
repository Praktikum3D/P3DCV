"""The training split must never reach the held out TartanAir environments.

Run from the repository root:
    pytest tests/test_split_guard.py

No GPU and no real TartanAir data are needed; the trees below only have to be rich enough for
`_discover_trajectories` to report a trajectory.
"""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from training.tartanair_dataset import HELD_OUT_ENVIRONMENTS, TartanAirDataset

REPO_ROOT = Path(__file__).resolve().parent.parent
CAMERA = "lcam_fish"


def _make_trajectory(root: Path, environment: str, difficulty: str = "Data_hard", traj: str = "P000") -> Path:
    """Create an unpacked trajectory tree `root/<environment>/<difficulty>/<traj>/image_<camera>`."""
    image_dir = root / environment / difficulty / traj / f"image_{CAMERA}"
    image_dir.mkdir(parents=True, exist_ok=True)
    for i in range(2):
        (image_dir / f"{i:06d}_{CAMERA}_image.png").write_bytes(b"")
    return root / environment


def _dataset(path: Path, *, is_eval: bool) -> TartanAirDataset:
    return TartanAirDataset(str(path), camera_name=CAMERA, is_eval=is_eval)


def test_training_split_rejects_tree_containing_held_out_environment(tmp_path: Path) -> None:
    _make_trajectory(tmp_path, "AmericanDiner")
    _make_trajectory(tmp_path, "HongKong")

    with pytest.raises(ValueError) as excinfo:
        _dataset(tmp_path, is_eval=False)

    message = str(excinfo.value)
    assert "HongKong" in message
    assert "HongKong" in message.split("for example", 1)[1]  # the offending path is named too
    assert "train_envs.txt" in message  # the way out is named too


def test_eval_split_may_read_the_same_tree(tmp_path: Path) -> None:
    _make_trajectory(tmp_path, "AmericanDiner")
    _make_trajectory(tmp_path, "HongKong")

    dataset = _dataset(tmp_path, is_eval=True)

    assert len(dataset.trajectories) == 2


def test_training_split_accepts_a_clean_tree(tmp_path: Path) -> None:
    _make_trajectory(tmp_path, "AmericanDiner")
    _make_trajectory(tmp_path, "ConstructionSite")

    dataset = _dataset(tmp_path, is_eval=False)

    assert len(dataset.trajectories) == 2


@pytest.mark.parametrize("environment", ["RetroOffice", "OfficeBuilding", "HongKongStreet", "RestaurantRow"])
def test_substring_matches_are_not_held_out(tmp_path: Path, environment: str) -> None:
    """Whole path components decide, so `RetroOffice` stays a training environment."""
    _make_trajectory(tmp_path, environment)

    dataset = _dataset(tmp_path, is_eval=False)

    assert len(dataset.trajectories) == 1


def test_parent_directory_with_a_held_out_name_inside_it_is_not_held_out(tmp_path: Path) -> None:
    """A directory above the data root whose name merely contains `Office` must not trigger."""
    root = tmp_path / "Office_backup" / "tartanair"
    _make_trajectory(root, "AmericanDiner", difficulty="Data_easy_Office")

    dataset = _dataset(root, is_eval=False)

    assert len(dataset.trajectories) == 1


@pytest.mark.parametrize("environment", list(HELD_OUT_ENVIRONMENTS))
def test_each_held_out_environment_triggers_on_its_own(tmp_path: Path, environment: str) -> None:
    root = tmp_path / environment.lower()
    _make_trajectory(root, "AmericanDiner")
    _make_trajectory(root, environment)

    with pytest.raises(ValueError) as excinfo:
        _dataset(root, is_eval=False)

    assert environment in str(excinfo.value)


def test_manifest_listing_a_held_out_environment_triggers(tmp_path: Path) -> None:
    """The manifest is the second way in, so it is guarded as well."""
    _make_trajectory(tmp_path, "AmericanDiner")
    _make_trajectory(tmp_path, "Office")
    manifest = tmp_path / "leaky_envs.txt"
    manifest.write_text("# training environments\nAmericanDiner\nOffice\n", encoding="utf-8")

    with pytest.raises(ValueError) as excinfo:
        _dataset(manifest, is_eval=False)

    assert "Office" in str(excinfo.value)


def test_manifest_without_held_out_environments_is_accepted(tmp_path: Path) -> None:
    _make_trajectory(tmp_path, "AmericanDiner")
    _make_trajectory(tmp_path, "RetroOffice")
    manifest = tmp_path / "train_envs.txt"
    manifest.write_text("AmericanDiner\nRetroOffice\n", encoding="utf-8")

    dataset = _dataset(manifest, is_eval=False)

    assert len(dataset.trajectories) == 2


def test_train_script_defaults_to_the_training_manifest() -> None:
    """Pin the default so it cannot quietly fall back to the directory holding every environment."""
    script = (REPO_ROOT / "slurm" / "train_tartanair.sh").read_text(encoding="utf-8")
    defaults = re.findall(r'^DATA_PATH="\$\{DATA_PATH:-(.*)\}"$', script, flags=re.MULTILINE)

    assert defaults == ["$DATA_DIR/tartanair/train_envs.txt"]
