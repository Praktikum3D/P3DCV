"""[P3DCV-KB] Test 8: pinhole mode (the default) is untouched (CPU).

* PoseEstimator built from config/erayzer_train_tartanair.yaml has the same
  module tree, parameters and forward outputs as at commit 063201a.
* The whole ERayZer forward of a small model gives bit-identical outputs to the
  063201a code (with the gsplat renderer replaced by a CPU stand-in), with and
  without black-border masking.
* The new train.compute_loss gives the same metrics as 063201a's without
  camera_reg.
"""

import copy

import pytest
import torch

from kb_helpers import (
    FakeRenderer,
    load_compute_loss,
    load_config,
    load_old_erayzer_module,
    old_source,
    setup_imports,
    synthetic_batch,
    tiny_config,
)

M = setup_imports()
erayzer = M.erayzer


def _tree(module):
    return [(name, type(m).__name__) for name, m in module.named_modules()]


@pytest.mark.parametrize("mode", ["pairwise", "global"])
@pytest.mark.parametrize("views", [10, 1])
def test_pose_estimator_unchanged(mode, views):
    old = load_old_erayzer_module()
    cfg = load_config("erayzer_train_tartanair.yaml")
    cfg.model.pose_latent.mode = mode
    assert cfg.model.get("camera") is None  # the existing config has no camera section
    torch.manual_seed(0)
    pe_old = old.PoseEstimator(copy.deepcopy(cfg))
    torch.manual_seed(0)
    pe_new = erayzer.PoseEstimator(copy.deepcopy(cfg))
    assert pe_new.camera_model == "pinhole"
    assert _tree(pe_old) == _tree(pe_new)
    sd_old, sd_new = pe_old.state_dict(), pe_new.state_dict()
    assert list(sd_old) == list(sd_new)
    assert all(torch.equal(sd_old[k], sd_new[k]) for k in sd_old)
    x = torch.randn(2 * views, cfg.model.transformer.d, generator=torch.Generator().manual_seed(1))
    assert torch.equal(pe_old(x, views), pe_new(x, views))


@pytest.mark.parametrize("black_border", [False, True])
def test_erayzer_forward_unchanged(black_border):
    old = load_old_erayzer_module()
    cfg = tiny_config("pinhole", black_border=black_border)
    del cfg.model.camera  # exactly an old-style config
    torch.manual_seed(0)
    m_old = old.ERayZer(copy.deepcopy(cfg)).eval()
    torch.manual_seed(0)
    m_new = erayzer.ERayZer(copy.deepcopy(cfg)).eval()
    assert _tree(m_old) == _tree(m_new)
    m_new.load_state_dict(m_old.state_dict())
    m_old.renderer = FakeRenderer(m_old.renderer)
    m_new.renderer = FakeRenderer(m_new.renderer)
    batch = synthetic_batch(b=2, v=10, circle=black_border)
    r_old, r_new = m_old(batch), m_new(batch)
    assert set(r_old) == set(r_new)  # no new keys in pinhole mode
    for key in ["render", "c2w", "fxfycxcy", "c2w_input", "fxfycxcy_input", "fxfycxcy_target", "pixelalign_xyz"]:
        assert torch.equal(r_old[key], r_new[key]), key
    if black_border:
        assert torch.equal(r_old.target_mask, r_new.target_mask)
    # the renderer is called exactly as before (no camera arguments)
    call = m_new.renderer.calls[0]
    assert call.camera_model == "pinhole" and call.radial_coeffs is None


def test_compute_loss_unchanged():
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as tmp:
        old_path = Path(tmp) / "train_063201a.py"
        old_path.write_text(old_source("train.py"))
        old_loss = load_compute_loss(old_path)
    new_loss = load_compute_loss()
    cfg = load_config("erayzer_train_tartanair.yaml")
    target = torch.rand(2, 3, 3, 16, 16)
    pred = torch.rand(2, 3, 3, 16, 16)
    mask = torch.rand(2, 3, 1, 16, 16) > 0.2
    from easydict import EasyDict as edict

    for result in [edict(render=pred, target_image=target), edict(render=pred, target_image=target, target_mask=mask)]:
        a = old_loss(result, {"image": target}, cfg, edict())
        b = new_loss(result, {"image": target}, cfg, edict(), step=123)
        assert set(a) == set(b)
        for key in a:
            assert torch.equal(torch.as_tensor(a[key]), torch.as_tensor(b[key])), key
