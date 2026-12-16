"""[P3DCV-KB] Mixture of datasets, e.g. TartanAir fisheye + DL3DV pinhole.

Each sample's source is drawn by weight with a generator seeded by the index,
so the same index always comes from the same source (and the same sample
index within it). All sources must yield the same keys with the same shapes
(same image size and number of views); this is checked on the first sample of
each source. If some sources return a "mask" ([v, 1, H, W] bool) and others do
not, an all-True mask is added to the others.
"""

from __future__ import annotations

import random
from typing import Any, Dict, List, Mapping, Optional, Tuple

import torch
from torch.utils.data import Dataset


def _signature(sample: Mapping[str, Any]) -> Dict[str, Tuple]:
    sig = {}
    for key, value in sample.items():
        if torch.is_tensor(value):
            sig[key] = (tuple(value.shape), str(value.dtype))
        else:
            sig[key] = (type(value).__name__,)
    return sig


class MixedDataset(Dataset):
    def __init__(
        self,
        datasets: Mapping[str, Dataset],
        weights: Mapping[str, float],
        seed: int = 0,
        stages: Optional[List[Dict[str, Any]]] = None,
        correspondences: Optional[Mapping[str, Any]] = None,
    ) -> None:
        if not datasets:
            raise ValueError("MixedDataset needs at least one dataset")
        missing = set(datasets) - set(weights)
        if missing:
            raise ValueError(f"MixedDataset: no weight for {sorted(missing)}")
        self.names: List[str] = list(datasets)
        self.datasets = dict(datasets)
        w = [float(weights[n]) for n in self.names]
        if any(x < 0 for x in w) or sum(w) <= 0:
            raise ValueError(f"MixedDataset: weights must be >= 0 with a positive sum, got {dict(weights)}")
        total = sum(w)
        self.weights = [x / total for x in w]
        self.base_weights = list(self.weights)
        # [P3DCV-CURRICULUM] stages with "mix_weights: {source: w}" change the mix
        # from their from_step on (sources not listed keep their base weight).
        self.stages = sorted(
            (dict(s) for s in (stages or []) if s.get("mix_weights")), key=lambda s: int(s.get("from_step", 0))
        )
        self.seed = int(seed)
        self._reference: Optional[Dict[str, Tuple]] = None
        self._reference_source: Optional[str] = None
        self._checked: set = set()
        self._add_mask: Optional[bool] = None
        # [P3DCV-PLUCKER] pixel matches between the views (training/correspondences.py), added
        # after the shape check so every source gets the same corr_* fields
        self.correspondences = None
        if correspondences:
            from training.correspondences import CorrespondenceBuilder

            self.correspondences = CorrespondenceBuilder(correspondences)

    def __len__(self) -> int:
        return sum(len(d) for d in self.datasets.values())

    def update_iteration(self, iteration: int) -> None:
        weights = list(self.base_weights)
        for stage in self.stages:
            if int(stage.get("from_step", 0)) <= int(iteration):
                mix = {str(k): float(v) for k, v in dict(stage["mix_weights"]).items()}
                weights = [mix.get(n, base) for n, base in zip(self.names, self.base_weights)]
        if sum(weights) > 0:
            self.weights = [x / sum(weights) for x in weights]
        for dataset in self.datasets.values():
            if hasattr(dataset, "update_iteration"):
                dataset.update_iteration(iteration)

    def source_of(self, index: int) -> Tuple[str, int]:
        """(source name, index within the source) of a sample index."""
        rng = random.Random(self.seed * 1_000_003 + int(index))
        name = rng.choices(self.names, weights=self.weights, k=1)[0]
        return name, rng.randrange(len(self.datasets[name]))

    def _check(self, name: str, sample: Dict[str, Any]) -> None:
        if self._add_mask is None:
            # first call (per worker): one sample of every source decides whether
            # masks have to be added, and their keys / shapes must agree
            has_mask = {}
            for other in self.names:
                probe = sample if other == name else self.datasets[other][0]
                has_mask[other] = "mask" in probe
                self._compare(other, probe)
            self._add_mask = any(has_mask.values())
        elif name not in self._checked:
            self._compare(name, sample)

    def _compare(self, name: str, sample: Dict[str, Any]) -> None:
        sig = _signature(sample)
        sig.pop("mask", None)
        if self._reference is None:
            self._reference, self._reference_source = sig, name
        elif sig != self._reference:
            a, b = self._reference, sig
            diff = {
                key: (a.get(key, "missing"), b.get(key, "missing"))
                for key in sorted(set(a) | set(b))
                if a.get(key) != b.get(key)
            }
            raise ValueError(
                f"MixedDataset: sources {self._reference_source!r} and {name!r} yield different "
                f"samples (key: ({self._reference_source}, {name})): {diff}. Use the same image size, "
                "number of views and keys for all sources."
            )
        self._checked.add(name)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        name, sub_index = self.source_of(index)
        sample = dict(self.datasets[name][sub_index])
        self._check(name, sample)
        if self._add_mask and "mask" not in sample:
            image = sample["image"]
            sample["mask"] = torch.ones(image.shape[0], 1, *image.shape[-2:], dtype=torch.bool)
        if self.correspondences is not None:
            sample = self.correspondences(sample)
        return sample
