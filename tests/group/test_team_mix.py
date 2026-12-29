"""The team training mix: its config, its sources and the angle based frame selection."""

from __future__ import annotations

import copy

import numpy as np
import torch
import yaml
from easydict import EasyDict as edict
from torch.utils.data import Dataset, default_collate

from conftest import ROOT
from training import datasets
from training.tartanair_dataset import rotation_angles_deg

CONFIG = ROOT / "config" / "erayzer_train_team.yaml"


class FakeDL3DV(Dataset):
    scene_paths = ["/x/scene0/scene.json"]

    def __init__(self, path, **kwargs):
        self.v, self.size = kwargs["num_views"], kwargs["image_size"]
        self.selector = kwargs["view_selector"]

    def __len__(self):
        return 40

    def __getitem__(self, index):
        v = self.v
        return {
            "image": torch.rand(v, 3, self.size, self.size),
            "fxfycxcy": torch.full((v, 4), 0.5),
            "c2w": torch.eye(4).repeat(v, 1, 1),
            "index": torch.stack([torch.arange(v), torch.zeros(v, dtype=torch.long)], dim=-1),
        }


def _config(tartanair_root, split_file):
    config = edict(yaml.safe_load(CONFIG.read_text()))
    config = copy.deepcopy(config)
    for source in ("tartanair_fish", "tartanair_front"):
        config.dataset.mix[source].data_path = str(tartanair_root)
        config.dataset.mix[source].split_file = split_file
    config.model.image_tokenizer.image_size = 32
    config.training.num_views = 4
    config.training.view_selector.min_frame_dist = 4
    config.training.view_selector.max_frame_dist = 10
    config.data_repeat = 10
    return config


def test_all_sources_mix_and_collate(tartanair_root, split_file, monkeypatch):
    monkeypatch.setattr(datasets, "DL3DVDataset", FakeDL3DV)
    mixed = datasets.build_dataset(_config(tartanair_root, split_file), split="train")
    assert mixed.weights == [0.5, 0.2, 0.3]
    assert mixed.datasets["dl3dv"].base.selector == {"type": "random"}
    samples = [mixed[i] for i in range(40)]
    assert {s["source"] for s in samples} == {"tartanair_fish", "tartanair_front", "dl3dv"}
    assert {s["environment"] for s in samples} <= {"RetroOffice", "Kitchen", "dl3dv"}
    default_collate(samples)


def test_angle_selector_keeps_the_rotation_limit(tartanair_root, split_file, monkeypatch):
    monkeypatch.setattr(datasets, "DL3DVDataset", FakeDL3DV)
    config = _config(tartanair_root, split_file)
    config.training.view_selector.max_angle_deg = 15.0  # the fake camera turns 2.3 degrees a frame
    fish = datasets.build_dataset(config, split="train").datasets["tartanair_fish"]
    poses = fish._load_poses(0)
    spans = set()
    for _ in range(50):
        frames = fish._select_views(len(poses), 0)
        assert len(set(frames)) == 4 and frames == sorted(frames)
        assert rotation_angles_deg(np.asarray(poses)[frames]).max() <= 15.0
        spans.add(frames[-1] - frames[0])
    assert max(spans) <= 6
