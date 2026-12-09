"""The group's train / val / test split, read from one file so every loader and every test agrees.

The split file (``config/splits/group_v1.yaml``) lists TartanAir ENVIRONMENTS for val and test;
train is every other environment found under the data root. Splitting by environment, not by
trajectory, keeps near duplicate frames of one scene out of two splits.

DL3DV is split by scene id with the rule of ``scripts/prepare_dl3dv_train.py`` (seeded draws from
the sorted ids), so the manifests it writes and `dl3dv_split` give the same scenes.
"""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

import yaml

SPLITS = ("train", "val", "test")
DEFAULT_SPLIT_FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config", "splits", "group_v1.yaml")


def load_split_file(path: Optional[str] = None) -> Dict[str, Any]:
    path = path or DEFAULT_SPLIT_FILE
    with open(path, "r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    data.setdefault("name", Path(path).stem)
    tartanair = data.setdefault("tartanair", {})
    for split in ("val", "test"):
        tartanair[split] = [str(e) for e in (tartanair.get(split) or [])]
    overlap = set(tartanair["val"]) & set(tartanair["test"])
    if overlap:
        raise ValueError(f"{path}: environments in both val and test: {sorted(overlap)}")
    return data


def environment_of(location: str) -> str:
    """Environment name of a TartanAir path: the folder before ``Data_easy`` / ``Data_hard``, else
    the first path component (record names look like ``Env/Data_hard/image_lcam_fish/P000``)."""
    parts = Path(location).parts
    for i, part in enumerate(parts):
        if part.startswith("Data_") and i > 0:
            return parts[i - 1]
    return parts[0] if parts else ""


def tartanair_split_of(environment: str, split_def: Mapping[str, Any]) -> str:
    tartanair = split_def.get("tartanair", {})
    if environment in tartanair.get("test", []):
        return "test"
    if environment in tartanair.get("val", []):
        return "val"
    return "train"


def filter_tartanair(records: Sequence[Any], split: str, split_def: Mapping[str, Any], location) -> List[Any]:
    """The records (trajectories) of one split. ``location(record)`` gives a path to read the
    environment from. Whole path components are compared, so RetroOffice is not Office."""
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
    kept = [r for r in records if tartanair_split_of(environment_of(location(r)), split_def) == split]
    if not kept:
        wanted = split_def.get("tartanair", {}).get(split, "every environment not in val or test")
        raise ValueError(f"no TartanAir trajectory of the {split} split ({wanted}) under the data path")
    return kept


def dl3dv_split(scene_ids: Iterable[str], split_def: Optional[Mapping[str, Any]] = None) -> Dict[str, List[str]]:
    """Scene ids per split, the rule of ``prepare_dl3dv_train.py --holdout N --test M --seed S``:
    val = Random(S).sample(sorted ids, N), test = Random(S + 1).sample(sorted rest, M)."""
    cfg = dict((split_def or {}).get("dl3dv", {}) or {})
    n_val, n_test, seed = int(cfg.get("val", 20)), int(cfg.get("test", 20)), int(cfg.get("seed", 0))
    ids = sorted(set(str(s) for s in scene_ids))
    if n_val + n_test >= len(ids):
        raise ValueError(f"DL3DV split asks for {n_val} val and {n_test} test scenes of {len(ids)}")
    val = set(random.Random(seed).sample(ids, n_val))
    rest = [s for s in ids if s not in val]
    test = set(random.Random(seed + 1).sample(rest, n_test))
    return {
        "train": [s for s in ids if s not in val and s not in test],
        "val": [s for s in ids if s in val],
        "test": [s for s in ids if s in test],
    }
