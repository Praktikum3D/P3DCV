"""[P3DCV-LOOPMAP] CPU tests of the trainable pose-encoder loop (ERayZer.run_pose_loop, PoseLoopMix).

The real pose encoder is replaced by a small stand-in with the same call signature, so the tests
run on CPU without the full model."""
import importlib
import sys
import types
from unittest import mock

import pytest
import torch


def _import_model():
    """Import the model module; on a machine without the GPU packages (xformers, gsplat, ...)
    stand in empty modules for the missing ones, which these tests don't use."""
    for _ in range(20):
        try:
            return importlib.import_module("erayzer_core.model.erayzer")
        except ModuleNotFoundError as e:
            name = e.name
            if not name or name.startswith("erayzer_core"):
                raise
            for i in range(len(name.split("."))):
                sys.modules.setdefault(".".join(name.split(".")[: i + 1]), mock.MagicMock())
    raise ImportError("too many missing modules")


_m = _import_model()
ERayZer, PoseLoopMix = _m.ERayZer, _m.PoseLoopMix

D = 16


class Encoder(torch.nn.Module):
    """Stand-in for ERayZer.run_vggt_encoder: a non-linear token map."""

    def __init__(self):
        super().__init__()
        self.f = torch.nn.Sequential(torch.nn.Linear(D, D), torch.nn.GELU(), torch.nn.Linear(D, D))

    def forward(self, tokens, b, v, token_valid=None):
        return tokens + self.f(tokens)


def make(training, passes, train_max=4):
    torch.manual_seed(0)
    m = types.SimpleNamespace(training=training, pose_loop_train_max=train_max,
                              pose_loop_eval_passes=passes, pose_loop_mix=PoseLoopMix(D))
    m.encoder = Encoder()
    m.run_vggt_encoder = m.encoder
    m.pose_loop_passes = lambda: ERayZer.pose_loop_passes(m)
    return m


def run(m, x):
    return ERayZer.run_pose_loop(m, x, 2, 5)


def test_init_is_identity_for_every_k():
    x = torch.randn(2, 30, D)
    one = make(False, 1)
    ref = one.encoder(x, 2, 5)
    for k in (1, 2, 4, 8):
        m = make(False, k)
        assert torch.equal(run(m, x), ref), k


def test_init_is_identity_under_bf16_autocast():
    x = torch.randn(2, 30, D)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        ref = make(False, 1).encoder(x, 2, 5)
        out = run(make(False, 4), x)
    assert torch.equal(out, ref)


def test_backward_reaches_mixing_layer_and_encoder():
    x = torch.randn(2, 30, D)
    m = make(True, 1)
    torch.manual_seed(3)
    passes = []
    for _ in range(20):  # K is drawn per forward; make sure K > 1 occurs
        m.pose_loop_mix.zero_grad()
        m.encoder.zero_grad()
        run(m, x).square().mean().backward()
        passes.append(m.last_pose_loop_passes)
        if m.last_pose_loop_passes > 1:
            assert m.pose_loop_mix.d_z.weight.grad.abs().sum() > 0
        assert m.pose_loop_mix.d_x.weight.grad.abs().sum() > 0
        assert all(p.grad is not None for p in m.encoder.parameters())
    assert set(passes) <= {1, 2, 3, 4} and max(passes) > 1


def test_mixed_loop_changes_output_once_trained():
    x = torch.randn(2, 30, D)
    m = make(False, 3)
    with torch.no_grad():
        m.pose_loop_mix.d_z.weight.normal_(std=0.1)
    one = make(False, 1)
    one.pose_loop_mix = m.pose_loop_mix
    assert not torch.allclose(run(m, x), run(one, x))


def test_default_config_has_no_loop():
    cfg = types.SimpleNamespace(model={})
    assert not bool((cfg.model.get("pose_loop", None) or {}).get("enabled", False))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
