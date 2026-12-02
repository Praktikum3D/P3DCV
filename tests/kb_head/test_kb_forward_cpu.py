"""[P3DCV-KB] ERayZer forward in kb mode on the CPU, with a differentiable
stand-in for the gsplat renderer (the real renderer is tested in
test_kb_model_cuda.py):

* result keys and shapes, renderer called with camera_model="kb" and the
  target views' coefficients, pooling over the real views;
* ray-valid masks: pixels the predicted camera cannot represent get no
  Gaussians (opacity) and no loss (target_mask), and zero Plücker tokens;
* gradients reach all five raw outputs through each route (Plücker tokens,
  placement, render) on its own;
* warm start from a pinhole checkpoint, and resuming a kb checkpoint;
* train.compute_loss adds the camera regularisers with the decaying prior weight.
"""

import copy
import math

import pytest
import torch
from easydict import EasyDict as edict

from kb_helpers import FakeRenderer, load_compute_loss, setup_imports, synthetic_batch, tiny_config

M = setup_imports()
erayzer, ch, cu = M.erayzer, M.camera_head, M.camera_utils
from erayzer_core.utils import image_mask  # noqa: E402


def _model(schedule=None, black_border=False, seed=0, head_raw=None):
    torch.manual_seed(seed)
    model = erayzer.ERayZer(tiny_config("kb", schedule=schedule, black_border=black_border))
    model.renderer = FakeRenderer(model.renderer)
    if head_raw is not None:  # put the head's (constant) output at a given camera
        with torch.no_grad():
            model.pose_predictor.kb_head.last.bias.copy_(head_raw)
    return model


def _raw(theta_e_deg, k_tilde, pe):
    return ch.raw_from_kb(math.radians(theta_e_deg), torch.tensor(k_tilde, dtype=torch.float64),
                          pe.kb_theta_min, pe.kb_theta_max, pe.kb_k_bound).float()


def test_result_keys_and_renderer_call():
    model = _model().train()
    batch = synthetic_batch(b=2, v=7)  # padded to 10 views
    res = model(batch, iter=0)
    assert res.radial_coeffs.shape == (20, 4) and res.fxfycxcy.shape == (20, 4)
    assert res.radial_coeffs_input.shape == (2, 5, 4) and res.radial_coeffs_target.shape == (2, 5, 4)
    assert res.theta_e.shape == (2,) and res.k_tilde.shape == (2, 4)
    assert torch.isfinite(res.camera_reg.monotone) and torch.isfinite(res.camera_reg.prior)
    # the camera is shared by the views of a sequence
    f4 = res.fxfycxcy.reshape(2, 10, 4)
    assert torch.equal(f4, f4[:, :1].expand_as(f4))
    # the head starts at the pretrained_pinhole prior: f = 1.25, theta_e = 21.8 deg
    torch.testing.assert_close(f4[:, 0, 0], torch.full((2,), 1.25), rtol=1e-5, atol=1e-5)
    call = model.renderer.calls[0]
    assert call.camera_model == "kb"
    assert torch.equal(call.radial_coeffs, res.radial_coeffs_target)
    # the prior camera represents every pixel: no masks
    assert res.target_mask is None and res.input_mask is None


def test_invalid_rays_are_masked():
    model = _model()
    pe = model.pose_predictor
    # psi' has a root at about 63 deg, the image corners are beyond it
    model.pose_predictor.kb_head.last.bias.data.copy_(_raw(60.0, [-0.3, 0.0, 0.0, 0.0], pe))
    model.train()
    res = model(synthetic_batch(b=1, v=10), iter=0)
    k = res.radial_coeffs_target[0, 0]
    f4 = res.fxfycxcy.reshape(1, 10, 4)[0, 0]
    # independent validity: theta_d < psi(theta_max)
    yy, xx = torch.meshgrid(torch.arange(32) + 0.5, torch.arange(32) + 0.5, indexing="ij")
    td = torch.sqrt(((xx - 16) / (f4[0] * 32)) ** 2 + ((yy - 16) / (f4[1] * 32)) ** 2)
    valid = td < cu.kb_psi(cu.kb_theta_max(k), k)
    assert 0 < int((~valid).sum()) < valid.numel() // 2
    assert res.target_mask is not None
    assert torch.equal(res.target_mask[0, 0, 0], valid)
    # Gaussians of invalid input pixels are invisible
    op = model.renderer.calls[0].opacity
    gs_valid = image_mask.gaussian_valid_mask(res.input_mask, 8)
    assert torch.equal(res.input_mask[0, 0, 0], valid)
    assert bool((op[~gs_valid.expand_as(op)] == image_mask.INVALID_OPACITY_LOGIT).all())
    # Plücker vectors of invalid rays are zero before the pose tokenizer
    plucker, v_mask = model._kb_plucker(res.c2w_input, res.fxfycxcy_input, res.radial_coeffs_input, True, True,
                                        "tokens")
    assert torch.equal(v_mask[0, 0], valid)
    assert bool(((plucker * v_mask)[:, :, ~valid] == 0).all())


def test_black_border_and_ray_masks_combine():
    model = _model(black_border=True)
    model.pose_predictor.kb_head.last.bias.data.copy_(_raw(60.0, [-0.3, 0.0, 0.0, 0.0], model.pose_predictor))
    res = model(synthetic_batch(b=1, v=10, circle=True), iter=0)
    border = image_mask.black_border_mask(synthetic_batch(b=1, v=10, circle=True)["image"])
    assert bool((res.target_mask <= border[:, res.target_idx[0]]).all())  # never more than the border mask


@pytest.mark.parametrize("routes", [{"tokens"}, {"placement"}, {"render"}])
def test_each_gradient_route_reaches_all_raw_outputs(routes):
    model = _model().train()
    model.kb_grad_routes = set(routes)
    # off the prior and with all outputs learned (no schedule)
    model.pose_predictor.kb_head.last.bias.data.copy_(_raw(40.0, [0.05, -0.02, 0.01, -0.005], model.pose_predictor))
    res = model(synthetic_batch(b=2, v=10), iter=0)
    res.camera_raw.retain_grad()
    res.render.mean().backward()
    g = res.camera_raw.grad
    assert g is not None and bool(torch.isfinite(g).all())
    assert bool((g.abs().sum(dim=0) > 0).all()), (routes, g)


def test_warm_start_from_pinhole_checkpoint():
    torch.manual_seed(0)
    pinhole = erayzer.ERayZer(tiny_config("pinhole"))
    model = _model()
    missing, unexpected = model.load_state_dict(pinhole.state_dict(), strict=False)
    assert not unexpected
    assert sorted(missing) == sorted(k for k in model.state_dict() if k.startswith("pose_predictor.kb_head."))
    pe = model.pose_predictor
    pe.init_kb_head_from_pinhole()
    assert torch.equal(pe.kb_head.first.weight, pe.canonical_k_head[0].weight)
    out = pe.kb_head(torch.randn(3, 64))
    assert torch.equal(out, pe.kb_raw_prior.expand(3, 5))
    # resuming a kb checkpoint: the kb head is in the state dict, nothing is missing
    kb_state = copy.deepcopy(model.state_dict())
    missing, _ = _model(seed=1).load_state_dict(kb_state, strict=False)
    assert not any(k.startswith("pose_predictor.kb_head.") for k in missing)


def test_compute_loss_adds_camera_regularisers():
    compute_loss = load_compute_loss()
    cfg = tiny_config("kb")
    target = torch.rand(1, 2, 3, 8, 8)
    reg = edict(monotone=torch.tensor(0.5), prior=torch.tensor(2.0))
    base = compute_loss(edict(render=target.clone(), target_image=target), {"image": target}, cfg, edict())
    for step, w in [(0, 1e-2), (50, 0.5 * (1e-2 + 1e-4)), (100, 1e-4), (1000, 1e-4)]:
        out = compute_loss(edict(render=target.clone(), target_image=target, camera_reg=reg), {"image": target},
                           cfg, edict(), step=step)
        torch.testing.assert_close(out.loss, base.loss + 1.0 * 0.5 + w * 2.0)
        assert float(out.cam_mono) == 0.5 and float(out.cam_prior) == 2.0


def test_bf16_autocast_steps_stay_finite_cpu():
    model = _model().train()
    model.pose_predictor.kb_head.last.bias.data.copy_(_raw(40.0, [0.05, -0.02, 0.01, -0.005], model.pose_predictor))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    compute_loss = load_compute_loss()
    cfg = tiny_config("kb")
    batch = synthetic_batch(b=1, v=10)
    for step in range(3):
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            res = model(batch, iter=step)
            out = compute_loss(res, batch, cfg, edict(), step=step)
        opt.zero_grad()
        out.loss.backward()
        opt.step()
        assert torch.isfinite(out.loss) and res.theta_e.dtype == torch.float32
        assert res.radial_coeffs.dtype == torch.float32
