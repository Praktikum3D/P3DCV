"""[P3DCV-KB] Tests 1-6: the KB camera head module (CPU).

1. kb_from_raw / raw_from_kb round trip; ranges; f > 0 for monotone cameras.
2. pretrained_pinhole prior: theta_e0 = 21.80 deg, k~0, f = 1.25; its rays match
   the pinhole rays to < 1e-4 px over a 256 x 256 image.
3. fit_kb_tilde: tan at 90 deg HFOV within 0.01 px; equidistant exactly 0.
4. kb_monotone_penalty: 0 for the priors and TartanAir, > 0 for a folding
   camera, and its gradient raises psi' where it is below eps.
5. Camera schedule: held outputs equal the prior exactly and get no gradient.
6. init_head_to_prior: the head outputs the prior for any input.
"""

import math

import pytest
import torch
from easydict import EasyDict as edict

from kb_helpers import DEG, load_config, setup_imports, tiny_config

M = setup_imports()
ch, cu, erayzer = M.camera_head, M.camera_utils, M.erayzer
TMIN, TMAX, B = 15 * DEG, 110 * DEG, 0.8


def _psi_tilde(theta, theta_e, k_tilde):
    """psi in the k~ basis, float64."""
    return theta * (1 + sum(k_tilde[i] * (theta / theta_e) ** (2 * i + 2) for i in range(4)))


# ----------------------------------------------------------------------------- 1


def test_round_trip_and_ranges():
    g = torch.Generator().manual_seed(0)
    theta_e = TMIN + (TMAX - TMIN) * (0.02 + 0.96 * torch.rand(1000, generator=g, dtype=torch.float64))
    k_tilde = B * (2 * torch.rand(1000, 4, generator=g, dtype=torch.float64) - 1) * 0.98
    raw = ch.raw_from_kb(theta_e, k_tilde, TMIN, TMAX, B)
    cam = ch.kb_from_raw(raw.float(), TMIN, TMAX, B)
    torch.testing.assert_close(cam.theta_e.double(), theta_e, rtol=0, atol=1e-6)
    torch.testing.assert_close(cam.k_tilde.double(), k_tilde, rtol=0, atol=1e-6)
    # raw -> camera -> raw for moderate raw values
    raw2 = (2 * torch.randn(1000, 5, generator=g)).clamp(-2.5, 2.5)  # tanh saturates in float32 beyond
    cam2 = ch.kb_from_raw(raw2, TMIN, TMAX, B)
    back = ch.raw_from_kb(cam2.theta_e.double(), cam2.k_tilde.double(), TMIN, TMAX, B)
    torch.testing.assert_close(back.float(), raw2, rtol=1e-4, atol=1e-4)


def test_ranges_and_positive_f_for_monotone_cameras():
    g = torch.Generator().manual_seed(1)
    raw = 4 * torch.randn(10000, 5, generator=g)
    cam = ch.kb_from_raw(raw, TMIN, TMAX, B, aspect_wh=1.5)
    assert bool(((cam.theta_e >= TMIN) & (cam.theta_e <= TMAX)).all())
    assert bool((cam.k_tilde.abs() <= B).all())
    t = torch.linspace(0, 1, 64)[None] * cam.theta_e[:, None]
    monotone = (cu.kb_dpsi(t, cam.radial_coeffs[:, None, :]) > 0).all(dim=1)
    assert int(monotone.sum()) > 1000
    assert bool((cam.f[monotone] > 0).all()) and bool(torch.isfinite(cam.f).all())
    # psi(theta_e) from the derived k equals theta_e (1 + sum k~), and f = 0.5 / psi(theta_e)
    psi_e = cu.kb_psi(cam.theta_e, cam.radial_coeffs)
    torch.testing.assert_close(psi_e[monotone], cam.psi_e[monotone], rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(cam.f[monotone], 0.5 / cam.psi_e[monotone], rtol=1e-6, atol=0)
    # normalised fxfycxcy: [f, f W / H, 0.5, 0.5]
    torch.testing.assert_close(cam.fxfycxcy[:, 1], cam.f * 1.5)
    assert bool((cam.fxfycxcy[:, 2:] == 0.5).all())


# ----------------------------------------------------------------------------- 2


def test_pretrained_pinhole_prior():
    theta_e0, k0 = ch.prior_camera({})
    assert abs(math.degrees(theta_e0) - 21.80) < 0.005
    expected = torch.tensor([4.826e-2, 2.799e-3, 1.585e-4, 1.271e-5], dtype=torch.float64)
    torch.testing.assert_close(k0, expected, rtol=2e-3, atol=0)
    raw0 = ch.raw_from_kb(theta_e0, k0, TMIN, TMAX, B)
    cam = ch.kb_from_raw(raw0.float()[None], TMIN, TMAX, B)
    assert abs(float(cam.f) - 1.25) < 1e-5
    # equidistant prior
    th, k = ch.prior_camera({"prior": "equidistant"})
    assert abs(math.degrees(th) - 50.0) < 1e-12 and bool((k == 0).all())


def test_prior_rays_match_pinhole():
    """KB rays of the prior camera vs pinhole rays (f = 1.25), 256 x 256, float64."""
    theta_e0, k0 = ch.prior_camera({})
    f_kb = 0.5 / float(_psi_tilde(torch.tensor(theta_e0, dtype=torch.float64), theta_e0, k0))
    radial = k0 / torch.tensor([theta_e0 ** (2 * i) for i in range(1, 5)], dtype=torch.float64)
    info = edict(height=256, width=256)
    eye = torch.eye(4, dtype=torch.float64)[None]
    rays_kb = erayzer.cam_info_to_plucker(
        eye, torch.tensor([[f_kb, f_kb, 0.5, 0.5]], dtype=torch.float64), info, normalized=True,
        return_moment=False, radial_coeffs=radial[None],
    )
    d = rays_kb[0, 3:]  # [3, h, w]
    f_px = 1.25 * 256
    u = 128 + f_px * d[0] / d[2]
    v = 128 + f_px * d[1] / d[2]
    yy, xx = torch.meshgrid(torch.arange(256, dtype=torch.float64), torch.arange(256, dtype=torch.float64),
                            indexing="ij")
    err = torch.maximum((u - (xx + 0.5)).abs(), (v - (yy + 0.5)).abs()).max()
    assert float(err) < 1e-4, float(err)


# ----------------------------------------------------------------------------- 3


def test_fit_tan_90deg_hfov():
    theta_e = 45 * DEG
    theta_fit = math.atan(math.sqrt(2.0))  # 54.74 deg, the corner of a square image
    k = ch.fit_kb_tilde(torch.tan, theta_e, theta_fit)
    t = torch.linspace(0, theta_fit, 4000, dtype=torch.float64)
    f = 0.5 / float(_psi_tilde(torch.tensor(theta_e, dtype=torch.float64), theta_e, k))
    err_px = (0.5 * 256 * torch.tan(t) - f * 256 * _psi_tilde(t, theta_e, k)).abs().max()
    assert float(err_px) < 0.01, float(err_px)


def test_fit_equidistant_is_zero():
    k = ch.fit_kb_tilde(lambda t: t, 97.5 * DEG, 2.0)
    assert float(k.abs().max()) < 1e-9


# ----------------------------------------------------------------------------- 4


def _corner(theta_e, k_tilde):
    """Camera and the upper end of its monotonicity check, as in ERayZer.forward."""
    cam = ch.kb_from_raw(ch.raw_from_kb(theta_e, k_tilde, TMIN, TMAX, B).float()[None], TMIN, TMAX, B)
    return cam, ch.kb_penalty_theta_hi(cam.theta_e, cam.f, cam.radial_coeffs)


def test_monotone_penalty_zero_for_priors_and_tartanair():
    for prior in ["pretrained_pinhole", "equidistant"]:
        th, k = ch.prior_camera({"prior": prior})
        cam, corner = _corner(th, k)
        assert float(ch.kb_monotone_penalty(cam.radial_coeffs, corner)) == 0.0
    # TartanAir lcam_fish: equidistant, f = 0.2938 (normalised by the width)
    f = torch.tensor([293.8 / 1000])
    k = torch.zeros(1, 4)
    corner = ch.kb_theta_corner(f, k)
    assert abs(float(corner) - 0.75 * math.pi) < 1e-5  # the corner is beyond kb_max_theta
    assert float(ch.kb_monotone_penalty(k, corner)) == 0.0


def test_monotone_penalty_positive_and_gradient_fixes_it():
    cam, corner = _corner(90 * DEG, torch.tensor([-0.6, -0.6, 0.0, 0.0], dtype=torch.float64))
    k = cam.radial_coeffs.detach().clone().requires_grad_(True)
    pen = ch.kb_monotone_penalty(k, corner)
    assert float(pen) > 0
    pen.backward()
    t = torch.linspace(0, 1, 32) * corner
    before = cu.kb_dpsi(t, k.detach()[0])
    after = cu.kb_dpsi(t, (k - 1e-3 * k.grad).detach()[0])
    low = before < 0.05
    assert bool(low.any()) and bool((after[low] > before[low]).all())


def test_monotone_penalty_sees_past_a_fold_inside_the_image():
    """kb-gt-reproj-3dgeer-kbgrad, step 4000: psi folds between theta_e and the corner. The check must not stop at the fold."""
    k = torch.tensor([[.2037, -.1094, -.0733, .0267], [.1738, -.0841, -.0417, .0137]])
    f = torch.tensor([110.0, 101.0]) / 256
    theta_e = ch.kb_theta_at_radius(0.5 / f, k)
    fold = cu.kb_theta_max(k)
    hi = ch.kb_penalty_theta_hi(theta_e, f, k)
    assert bool((hi > fold + 20 * DEG).all())
    assert float(ch.kb_monotone_penalty(k, hi)) > 5 * float(ch.kb_monotone_penalty(k, fold))
    for _ in range(3000):  # descending the penalty removes the fold
        k = k.detach().requires_grad_(True)
        ch.kb_monotone_penalty(k, ch.kb_penalty_theta_hi(theta_e, f, k)).backward()
        k = k - 1e-2 * k.grad
    assert bool((cu.kb_theta_max(k.detach()) >= ch.kb_theta_corner(f, k) + 1e-3).all())


# ----------------------------------------------------------------------------- 5 / 6


SCHEDULE = [
    {"from_step": 0, "learn": []},
    {"from_step": 1000, "learn": ["theta_e"]},
    {"from_step": 3000, "learn": ["theta_e", "k1", "k2"]},
    {"from_step": 8000, "learn": ["theta_e", "k1", "k2", "k3", "k4"]},
]


def _pose_estimator(schedule=SCHEDULE, seed=0):
    torch.manual_seed(seed)
    pe = erayzer.PoseEstimator(tiny_config("kb", schedule=schedule)).train()
    # move the last layer away from the prior so that learned outputs differ from it
    with torch.no_grad():
        pe.kb_head.last.weight.normal_(0, 0.05)
        pe.kb_head.last.bias.add_(0.3)
    return pe


@pytest.mark.parametrize("step,learned", [(0, []), (1500, ["theta_e"]), (5000, ["theta_e", "k1", "k2"]),
                                          (9000, ["theta_e", "k1", "k2", "k3", "k4"])])
def test_camera_schedule_holds_outputs_at_prior(step, learned):
    pe = _pose_estimator()
    v = 10
    x = torch.randn(2 * v, 64, generator=torch.Generator().manual_seed(3))
    cam_info, cam = pe(x, v, num_real_views=7, iter=step, aspect_wh=1.0)
    cam.raw.retain_grad()
    held = torch.tensor([n not in learned for n in ch.KB_OUTPUT_NAMES])
    prior_cam = ch.kb_from_raw(pe.kb_raw_prior[None].expand(2, 5), pe.kb_theta_min, pe.kb_theta_max, pe.kb_k_bound)
    # held outputs are exactly the prior (also after the activations)
    assert torch.equal(cam.raw_used[:, held], pe.kb_raw_prior[held].expand(2, -1))
    if held[0]:
        assert torch.equal(cam.theta_e, prior_cam.theta_e)
    assert torch.equal(cam.k_tilde[:, held[1:]], prior_cam.k_tilde[:, held[1:]])
    loss = cam.theta_e.sum() + cam.k_tilde.sum() + cam.f.sum() + cam_info.sum()
    loss.backward()
    assert bool((cam.raw.grad[:, held] == 0).all())
    assert bool((pe.kb_head.last.weight.grad[held] == 0).all()) and bool((pe.kb_head.last.bias.grad[held] == 0).all())
    if learned:
        assert bool((cam.raw.grad[:, ~held] != 0).all())
        assert bool((pe.kb_head.last.weight.grad[~held].abs().sum(dim=1) > 0).all())
    # cam_info carries the KB fxfycxcy for every view
    torch.testing.assert_close(cam_info.reshape(2, v, -1)[..., -4:], cam.fxfycxcy[:, None].expand(2, v, 4))


def test_schedule_not_applied_in_eval_and_absent_schedule_learns_all():
    pe = _pose_estimator().eval()
    x = torch.randn(10, 64)
    _, cam = pe(x, 10, num_real_views=10, iter=0)
    assert cam.learn_mask is None and not torch.equal(cam.raw_used, pe.kb_raw_prior[None])
    pe = _pose_estimator(schedule=None)
    _, cam = pe(x, 10, num_real_views=10, iter=0)
    assert cam.learn_mask is None


def test_pooling_uses_real_views_only():
    pe = _pose_estimator()
    x = torch.randn(1, 10, 64)
    _, cam_a = pe(x, 10, num_real_views=6, iter=99999)
    x2 = x.clone()
    x2[:, 6:] = torch.randn(1, 4, 64)  # padded copies
    _, cam_b = pe(x2, 10, num_real_views=6, iter=99999)
    torch.testing.assert_close(cam_a.raw, cam_b.raw)


def test_init_head_to_prior_outputs_prior():
    torch.manual_seed(0)
    head = ch.KBIntrinsicsHead(32)
    theta_e0, k0 = ch.prior_camera({})
    ch.init_head_to_prior(head, theta_e0, k0, TMIN, TMAX, B)
    raw0 = ch.raw_from_kb(theta_e0, k0, TMIN, TMAX, B).float()
    out = head(torch.randn(7, 32) * 5)
    assert torch.equal(out, raw0.expand(7, 5))


def test_kb_config_files_load():
    cfg = load_config("erayzer_train_kb_tartanair.yaml")
    assert cfg.model.camera.model == "kb" and cfg.training.freeze_focal_steps == 0
    assert [s.from_step for s in cfg.training.camera_schedule] == [0, 1000, 3000, 8000]
    assert cfg.training.camera_schedule[2].learn == ["theta_e", "k1", "k2"]
    assert ch.parse_camera_schedule(cfg.training.camera_schedule) is not None
    mixed = load_config("erayzer_train_kb_gt_reproj_3dgeer_kbgrad.yaml")
    assert mixed.dataset.name == "mixed" and set(mixed.dataset.mix) == {"tartanair_fish", "tartanair_front", "dl3dv"}
    assert mixed.training.checkpoint_dir != cfg.training.checkpoint_dir


def test_no_ray_share():
    from training.validation import no_ray_share
    data = torch.ones(2, 3, 1, 4, 4)
    data[:, :, :, 0] = 0  # black border, not the camera's fault
    batch = {"image": torch.zeros(2, 3, 3, 4, 4), "data_mask": data}
    mask = torch.ones(2, 2, 1, 4, 4, dtype=torch.bool)
    mask[:, :, :, 0] = False
    mask[1, :, :, 3] = False  # sample 1 has no ray on one of the three valid rows
    result = {"target_idx": torch.tensor([[0, 2], [1, 2]]), "target_mask": mask}
    share = no_ray_share(result, batch)
    assert share[0] == 0 and abs(share[1] - 1 / 3) < 1e-6
    assert no_ray_share({"target_mask": None}, batch) == [0.0, 0.0]
