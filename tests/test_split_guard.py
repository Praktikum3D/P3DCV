"""The training split must never reach the held out TartanAir environments.

Run from the repository root:
    pytest tests/test_split_guard.py

No GPU and no real TartanAir data are needed. Both storage layouts of `docs/datasets/tartanair.md`
are covered, the unpacked tree and the one `image_<camera>.zip` per environment and difficulty that
the cluster actually trains on.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import List, Optional, Set

import pytest
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from training.tartanair_dataset import (
    HELD_OUT_ENVIRONMENTS,
    TartanAirDataset,
    _TrajectoryRecord,
    _assert_no_held_out_environments,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
CAMERA = "lcam_fish"
TRAIN_CONFIG = REPO_ROOT / "config" / "erayzer_train_tartanair.yaml"

# Reserved on 2026-11-29 as an untouched measurement set for the camera criterion. They are held
# out like the test split, but unlike it they must not be read by evaluation either, because every
# look at them spends them.
RESERVED_FOR_MEASUREMENT = ("JapaneseAlley", "Restaurant")


def _make_trajectory(root: Path, environment: str, difficulty: str = "Data_hard", traj: str = "P000") -> Path:
    """Create an unpacked trajectory tree `root/<environment>/<difficulty>/<traj>/image_<camera>`."""
    image_dir = root / environment / difficulty / traj / f"image_{CAMERA}"
    image_dir.mkdir(parents=True, exist_ok=True)
    for i in range(2):
        (image_dir / f"{i:06d}_{CAMERA}_image.png").write_bytes(b"")
    return root / environment


def _make_archive(root: Path, environment: str, difficulty: str = "Data_hard", traj: str = "P000") -> Path:
    """Create `root/<environment>/<difficulty>/image_<camera>.zip`, the layout used on the cluster."""
    archive = root / environment / difficulty / f"image_{CAMERA}.zip"
    archive.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if archive.exists() else "w"
    with zipfile.ZipFile(archive, mode) as zf:
        for i in range(2):
            zf.writestr(f"{traj}/image_{CAMERA}/{i:06d}_{CAMERA}_image.png", b"")
        zf.writestr(f"{traj}/pose_lcam_front.txt", "0 0 0 0 0 0 1\n0 0 0 0 0 0 1\n")
    return archive


def _dataset(path: Path, *, is_eval: bool) -> TartanAirDataset:
    return TartanAirDataset(str(path), camera_name=CAMERA, is_eval=is_eval)


def _non_path_tokens(message: str) -> List[str]:
    """Words of the message that are not filesystem paths, so example paths cannot satisfy a check."""
    return [token for token in re.split(r"\s+", message) if "/" not in token]


# --- the unpacked tree -------------------------------------------------------------------------


def test_training_split_rejects_tree_containing_held_out_environment(tmp_path: Path) -> None:
    _make_trajectory(tmp_path, "AmericanDiner")
    _make_trajectory(tmp_path, "HongKong")

    with pytest.raises(ValueError) as excinfo:
        _dataset(tmp_path, is_eval=False)

    message = str(excinfo.value)
    # The environment must be named as a name, not merely be part of the example path.
    assert any("HongKong" in token for token in _non_path_tokens(message)), message
    # The offending path is named too.
    assert any("HongKong" in token for token in re.split(r"\s+", message) if "/" in token), message
    # And the way out.
    assert "train_envs.txt" in message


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


# --- the zipped layout the cluster trains on ---------------------------------------------------


def test_training_split_rejects_held_out_archive(tmp_path: Path) -> None:
    _make_archive(tmp_path, "AmericanDiner")
    _make_archive(tmp_path, "HongKong")

    with pytest.raises(ValueError) as excinfo:
        _dataset(tmp_path, is_eval=False)

    message = str(excinfo.value)
    assert any("HongKong" in token for token in _non_path_tokens(message)), message
    assert f"image_{CAMERA}.zip" in message, message


def test_eval_split_may_read_held_out_archives(tmp_path: Path) -> None:
    _make_archive(tmp_path, "AmericanDiner")
    _make_archive(tmp_path, "HongKong")

    dataset = _dataset(tmp_path, is_eval=True)

    assert len(dataset.trajectories) == 2
    assert all(record.archive_path is not None for record in dataset.trajectories)


def test_training_split_accepts_clean_archives(tmp_path: Path) -> None:
    _make_archive(tmp_path, "AmericanDiner")
    _make_archive(tmp_path, "RetroOffice")

    dataset = _dataset(tmp_path, is_eval=False)

    assert len(dataset.trajectories) == 2
    assert all(record.archive_path is not None for record in dataset.trajectories)


# --- whole components, not substrings ----------------------------------------------------------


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


# --- the list of held out environments ---------------------------------------------------------


def test_held_out_environments_are_pinned() -> None:
    """Pin the literal list, otherwise dropping an entry would only drop a parametrized case."""
    assert HELD_OUT_ENVIRONMENTS == ("HongKong", "Office", "JapaneseAlley", "Restaurant")


@pytest.mark.parametrize("environment", list(HELD_OUT_ENVIRONMENTS))
def test_each_held_out_environment_triggers_on_its_own(tmp_path: Path, environment: str) -> None:
    root = tmp_path / environment.lower()
    _make_trajectory(root, "AmericanDiner")
    _make_trajectory(root, environment)

    with pytest.raises(ValueError) as excinfo:
        _dataset(root, is_eval=False)

    assert any(environment in token for token in _non_path_tokens(str(excinfo.value)))


# --- the manifest route ------------------------------------------------------------------------


def test_manifest_listing_a_held_out_environment_triggers(tmp_path: Path) -> None:
    """The manifest is the second way in, so it is guarded as well."""
    _make_trajectory(tmp_path, "AmericanDiner")
    _make_trajectory(tmp_path, "Office")
    manifest = tmp_path / "leaky_envs.txt"
    manifest.write_text("# training environments\nAmericanDiner\nOffice\n", encoding="utf-8")

    with pytest.raises(ValueError) as excinfo:
        _dataset(manifest, is_eval=False)

    assert any("Office" in token for token in _non_path_tokens(str(excinfo.value)))


def test_manifest_without_held_out_environments_is_accepted(tmp_path: Path) -> None:
    _make_trajectory(tmp_path, "AmericanDiner")
    _make_trajectory(tmp_path, "RetroOffice")
    manifest = tmp_path / "train_envs.txt"
    manifest.write_text("AmericanDiner\nRetroOffice\n", encoding="utf-8")

    dataset = _dataset(manifest, is_eval=False)

    assert len(dataset.trajectories) == 2


def test_absolute_manifest_entry_through_a_symlink_triggers(tmp_path: Path) -> None:
    """Absolute manifest entries keep their own spelling, so the guard has to resolve them."""
    real = tmp_path / "real"
    _make_trajectory(real, "AmericanDiner")
    _make_trajectory(real, "HongKong")

    links = tmp_path / "links"
    links.mkdir()
    (links / "clean").symlink_to(real / "AmericanDiner" / "Data_hard", target_is_directory=True)
    (links / "sneaky").symlink_to(real / "HongKong" / "Data_hard", target_is_directory=True)
    manifest = links / "train_envs.txt"
    manifest.write_text(f"{links / 'clean'}\n{links / 'sneaky'}\n", encoding="utf-8")

    with pytest.raises(ValueError) as excinfo:
        _dataset(manifest, is_eval=False)

    assert any("HongKong" in token for token in _non_path_tokens(str(excinfo.value)))


def test_symlink_named_after_a_held_out_environment_triggers(tmp_path: Path) -> None:
    """The guard fails closed in both directions, so the spelling counts even when the target is clean."""
    real = tmp_path / "real"
    _make_trajectory(real, "AmericanDiner")

    links = tmp_path / "tartanair"
    links.mkdir()
    (links / "Office").symlink_to(real / "AmericanDiner", target_is_directory=True)
    manifest = links / "train_envs.txt"
    manifest.write_text(f"{links / 'Office'}\n", encoding="utf-8")

    with pytest.raises(ValueError) as excinfo:
        _dataset(manifest, is_eval=False)

    assert any("Office" in token for token in _non_path_tokens(str(excinfo.value)))


# --- the default of the training launcher ------------------------------------------------------


def _long_sleep_pids() -> Set[str]:
    """Pids of running `sleep 600` processes, the background pruner of the training script."""
    proc = Path("/proc")
    if not proc.is_dir():
        return set()
    pids: Set[str] = set()
    for entry in proc.iterdir():
        if not entry.name.isdigit():
            continue
        try:
            argv = (entry / "cmdline").read_bytes().split(b"\0")
        except OSError:
            continue
        if len(argv) >= 2 and Path(argv[0].decode("utf-8", "replace")).name == "sleep" and argv[1] == b"600":
            pids.add(entry.name)
    return pids


def _resolved_train_path(tmp_path: Path, data_path: Optional[str] = None) -> str:
    """Run `slurm/train_tartanair.sh` with a stubbed environment and read back what it passes on.

    This resolves the value the way the script does instead of matching its source text, so a later
    unconditional assignment to DATA_PATH cannot slip past the check.

    The script starts a background loop around `sleep 600`. It is cut short three ways so that no
    arrangement of it leaves a process behind unnoticed: a shell function, a `sleep` on PATH that
    exits non zero for `command sleep`, and a check for new `sleep 600` processes afterwards that
    catches even an absolute `/bin/sleep`.
    """
    stub_repo = tmp_path / "stub_repo"
    (stub_repo / "slurm").mkdir(parents=True)
    project_dir = tmp_path / "project"
    runs_dir = tmp_path / "runs"
    runs_dir.mkdir()
    captured = tmp_path / "captured_command.txt"
    (stub_repo / "slurm" / "common.sh").write_text(
        "\n".join(
            [
                f'export PROJECT_DIR="{project_dir}"',
                'export DATA_DIR="$PROJECT_DIR/data"',
                f'export RUNS_DIR="{runs_dir}"',
                'export PRETRAINED_DIR="$PROJECT_DIR/checkpoints/pretrained"',
                "# Capture the final command instead of entering a container.",
                f'in_container() {{ printf "%s\\n" "$@" > "{captured}"; }}',
                "# End the background pruner loop at once, see the docstring of the caller.",
                "sleep() { return 1; }",
                "",
            ]
        ),
        encoding="utf-8",
    )

    shim_dir = tmp_path / "shim_bin"
    shim_dir.mkdir()
    shim_sleep = shim_dir / "sleep"
    shim_sleep.write_text("#!/bin/sh\nexit 1\n", encoding="utf-8")
    shim_sleep.chmod(0o755)

    env = dict(os.environ)
    env.update({"REPO_DIR": str(stub_repo), "USER": "tester", "WANDB_PROJECT": "", "RUN_NAME": "pin-check"})
    env["PATH"] = f"{shim_dir}{os.pathsep}{env.get('PATH', '')}"
    if data_path is not None:
        env["DATA_PATH"] = data_path
    else:
        env.pop("DATA_PATH", None)

    sleepers_before = _long_sleep_pids()
    log = tmp_path / "script.log"
    with log.open("w", encoding="utf-8") as handle:
        result = subprocess.run(
            ["bash", str(REPO_ROOT / "slurm" / "train_tartanair.sh")],
            env=env,
            stdout=handle,
            stderr=handle,
            timeout=120,
        )
    leaked = _long_sleep_pids() - sleepers_before
    assert not leaked, f"the script left background sleep processes behind: {sorted(leaked)}"
    assert result.returncode == 0, log.read_text(encoding="utf-8")

    command = captured.read_text(encoding="utf-8")
    match = re.search(r"-s dataset\.train_path (\S+)", command)
    assert match is not None, command
    return match.group(1)


def test_train_script_defaults_to_the_training_manifest(tmp_path: Path) -> None:
    """The default must be the manifest, never the directory that also holds the test split."""
    resolved = _resolved_train_path(tmp_path)

    assert resolved == str(tmp_path / "project" / "data" / "tartanair" / "train_envs.txt")


def test_train_script_falls_back_when_data_path_is_set_but_empty(tmp_path: Path) -> None:
    """An exported but empty DATA_PATH must still land on the manifest, not on an empty path."""
    resolved = _resolved_train_path(tmp_path, data_path="")

    assert resolved == str(tmp_path / "project" / "data" / "tartanair" / "train_envs.txt")


def test_train_script_keeps_a_data_path_from_the_environment(tmp_path: Path) -> None:
    resolved = _resolved_train_path(tmp_path, data_path="/somewhere/else/my_envs.txt")

    assert resolved == "/somewhere/else/my_envs.txt"


# --- the paths of the training config ----------------------------------------------------------


def _config_dataset_section() -> dict:
    """The `dataset` section of `config/erayzer_train_tartanair.yaml`."""
    with TRAIN_CONFIG.open("r", encoding="utf-8") as handle:
        return dict(yaml.safe_load(handle)["dataset"])


def test_config_train_path_is_a_manifest_and_not_a_directory() -> None:
    """A bare `python train.py --config ...` must aim at the manifest, not at the data root.

    The suffix is what `_discover_trajectories` goes by when it decides whether a path is a
    manifest, so it is the property that actually decides, not the file name.
    """
    train_path = Path(str(_config_dataset_section()["train_path"]))

    assert train_path.suffix == ".txt", train_path


def test_config_train_path_agrees_with_the_default_of_the_training_launcher(tmp_path: Path) -> None:
    """Config and launcher must name the same manifest, otherwise one of them drifts off unseen."""
    launcher_default = Path(_resolved_train_path(tmp_path))
    train_path = Path(str(_config_dataset_section()["train_path"]))

    assert train_path.name == launcher_default.name


def test_config_eval_path_names_a_held_out_environment() -> None:
    """Evaluation must not measure on an environment that training reads.

    The repository has exactly one definition of held out, the guard itself, so the sharpest check
    is to hand the configured eval path to the guard as if it were a training trajectory and
    require it to be refused. That inherits the whole component comparison, so a training
    environment such as `HongKongStreet` would not satisfy it, and it keeps following
    `HELD_OUT_ENVIRONMENTS` if that list ever changes.
    """
    eval_path = str(_config_dataset_section()["eval_path"])
    record = _TrajectoryRecord(name="eval", archive_path=eval_path, frame_entries=(), pose_entry=None)

    with pytest.raises(ValueError) as excinfo:
        _assert_no_held_out_environments([record], eval_path)

    assert any(env in token for env in HELD_OUT_ENVIRONMENTS for token in _non_path_tokens(str(excinfo.value)))


def test_config_eval_path_spares_the_environments_reserved_for_measurement() -> None:
    """The holdout reserved on 2026-11-29 stays unused, so it can still measure the camera."""
    eval_path = Path(str(_config_dataset_section()["eval_path"]))

    spent = sorted(set(eval_path.parts) & set(RESERVED_FOR_MEASUREMENT))

    assert not spent, f"the reserved measurement environments must not be evaluated on: {spent}"
