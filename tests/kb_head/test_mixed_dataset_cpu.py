"""[P3DCV-KB] Test 7: MixedDataset (CPU) and its registration as dataset.name: mixed."""

import sys
import types

import pytest
import torch
from easydict import EasyDict as edict

from kb_helpers import REPO_ROOT  # noqa: F401  (puts the repository on sys.path)


def _import_mixed():
    from training.mixed_dataset import MixedDataset

    return MixedDataset


class FakeDataset(torch.utils.data.Dataset):
    def __init__(self, n, family, size=8, views=3, mask=False, extra_key=None):
        self.n, self.family, self.size, self.views, self.mask, self.extra_key = n, family, size, views, mask, extra_key
        self.iteration = None

    def __len__(self):
        return self.n

    def update_iteration(self, it):
        self.iteration = it

    def __getitem__(self, i):
        out = {
            "image": torch.full((self.views, 3, self.size, self.size), float(i)),
            "fxfycxcy": torch.zeros(self.views, 4),
            "camera_family": torch.tensor(self.family),
        }
        if self.mask:
            out["mask"] = torch.zeros(self.views, 1, self.size, self.size, dtype=torch.bool)
        if self.extra_key:
            out[self.extra_key] = torch.zeros(1)
        return out


def test_weights_and_reproducibility():
    MixedDataset = _import_mixed()
    ds = MixedDataset({"a": FakeDataset(50, 0), "b": FakeDataset(200, 1)}, {"a": 0.3, "b": 0.7}, seed=1)
    assert len(ds) == 250
    sources = [ds.source_of(i)[0] for i in range(10000)]
    frac_a = sources.count("a") / len(sources)
    assert abs(frac_a - 0.3) < 0.02, frac_a
    # same index -> same source and sub-index, also in a fresh instance
    ds2 = MixedDataset({"a": FakeDataset(50, 0), "b": FakeDataset(200, 1)}, {"a": 0.3, "b": 0.7}, seed=1)
    assert [ds.source_of(i) for i in range(100)] == [ds2.source_of(i) for i in range(100)]
    for i in range(20):
        name, _ = ds.source_of(i)
        assert int(ds[i]["camera_family"]) == (0 if name == "a" else 1)
    ds.update_iteration(7)
    assert ds.datasets["a"].iteration == 7 and ds.datasets["b"].iteration == 7


def test_mismatch_raises():
    MixedDataset = _import_mixed()
    ds = MixedDataset({"a": FakeDataset(10, 0), "b": FakeDataset(10, 1, extra_key="depth")}, {"a": 1, "b": 1})
    with pytest.raises(ValueError, match="different"):
        ds[0]
    ds = MixedDataset({"a": FakeDataset(10, 0), "b": FakeDataset(10, 1, size=16)}, {"a": 1, "b": 1})
    with pytest.raises(ValueError, match="image"):
        ds[0]


def test_mask_added_where_missing():
    MixedDataset = _import_mixed()
    ds = MixedDataset({"a": FakeDataset(10, 0), "b": FakeDataset(10, 1, mask=True)}, {"a": 1, "b": 1})
    for i in range(30):
        sample = ds[i]
        assert sample["mask"].shape == (3, 1, 8, 8)
        if ds.source_of(i)[0] == "a":
            assert bool(sample["mask"].all())
    # no source with masks: nothing added
    ds = MixedDataset({"a": FakeDataset(10, 0), "b": FakeDataset(10, 1)}, {"a": 1, "b": 1})
    assert "mask" not in ds[0]


def test_registered_as_mixed(monkeypatch):
    """dataset.name: mixed builds one dataset per mix entry with its own keys."""
    try:
        import PIL  # noqa: F401
    except ImportError:  # the dataset modules only use PIL when loading images
        pil = types.ModuleType("PIL")
        pil.Image = types.ModuleType("PIL.Image")
        monkeypatch.setitem(sys.modules, "PIL", pil)
        monkeypatch.setitem(sys.modules, "PIL.Image", pil.Image)
    from training import datasets as reg

    built = []

    def fake_tartanair(path, **kwargs):
        built.append(("tartanair", path, kwargs.get("camera_name")))
        return FakeDataset(5, 1)

    def fake_dl3dv(path, **kwargs):
        built.append(("dl3dv", path, None))
        return FakeDataset(5, 0)

    monkeypatch.setattr(reg, "TartanAirDataset", fake_tartanair)
    monkeypatch.setattr(reg, "DL3DVDataset", fake_dl3dv)
    cfg = edict(
        dataset=edict(name="mixed", mix=edict(
            tartanair=edict(weight=0.5, train_path="/t", camera_name="lcam_fish"),
            dl3dv=edict(weight=0.5, train_manifest_path="/d.txt"),
        )),
        model=edict(image_tokenizer=edict(image_size=8, patch_size=4)),
        training=edict(num_views=3, num_input_views=2, view_selector=edict(type="random")),
    )
    ds = reg.build_dataset(cfg, split="train")
    assert sorted(built) == [("dl3dv", "/d.txt", None), ("tartanair", "/t", "lcam_fish")]
    assert len(ds) == 10
