"""[P3DCV-KB] Tests 9-12 on the GPU with our gsplat fork (slurm/test_kb_head.sh).

9.  Pinhole mode unchanged: on a fixed synthetic batch the loss (and the render)
    equals that of commit 063201a's code, run in a separate process from the
    old sources ($KB_HEAD_OLD_CODE or `git show 063201a:<path>`).
10. Step-0 equivalence: with erayzer_multi.pt and the TartanAir sample archive,
    kb mode at the pretrained_pinhole prior renders within 0.1 dB PSNR of
    pinhole mode on the same batch (skipped if either file is missing).
11. Gradients: one forward / backward in kb mode with all five outputs learned;
    the raw outputs get finite, non-zero gradients through each route on its
    own (Plücker tokens, placement, render).
12. No NaN in 20 optimizer steps on a synthetic batch in bf16 autocast.
"""

import copy
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest
import torch
from easydict import EasyDict as edict

from kb_helpers import (
    OLD_REV,
    REPO_ROOT,
    load_compute_loss,
    load_config,
    old_source,
    report,
    requires_cuda,
    setup_imports,
    synthetic_batch,
    tiny_config,
)

pytestmark = requires_cuda
DEV = "cuda"


def _erayzer():
    return setup_imports().erayzer


# ----------------------------------------------------------------------------- 9

OLD_RUNNER = r'''
import ast, sys, torch, torch.nn.functional as F
from typing import Dict
from easydict import EasyDict as edict
old_root, data_path, out_path = sys.argv[1:4]
sys.path.insert(0, old_root)
import erayzer_core  # the 063201a package
from erayzer_core.model.erayzer import ERayZer
assert erayzer_core.__file__.startswith(old_root), erayzer_core.__file__
src = open(old_root + "/train.py").read()
fn = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "compute_loss")
ns = {"torch": torch, "F": F, "edict": edict, "Dict": Dict}
exec(compile(ast.Module(body=[fn], type_ignores=[]), "train.py", "exec"), ns)
d = torch.load(data_path)
model = ERayZer(d["config"]).cuda().train()
model.load_state_dict(d["state"])
batch = {k: v.cuda() for k, v in d["batch"].items()}
torch.manual_seed(0)
with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
    res = model(batch, iter=0)
    m = ns["compute_loss"](res, batch, d["config"], edict())
torch.save({"loss": m.loss.float().cpu(), "render": res.render.float().cpu(), "c2w": res.c2w.float().cpu()}, out_path)
'''


def _old_tree(tmp: Path) -> Path:
    """Directory with erayzer_core/ and train.py at 063201a."""
    root = os.environ.get("KB_HEAD_OLD_CODE")
    if root and (Path(root) / "erayzer_core").is_dir():
        return Path(root)
    files = subprocess.run(["git", "-C", str(REPO_ROOT), "ls-files", "erayzer_core", "train.py"],
                           capture_output=True, text=True)
    if files.returncode != 0:
        pytest.skip("no 063201a sources: set KB_HEAD_OLD_CODE (slurm/test_kb_head.sh does) or run in a git checkout")
    for rel in files.stdout.split():
        res = subprocess.run(["git", "-C", str(REPO_ROOT), "show", f"{OLD_REV}:{rel}"], capture_output=True)
        if res.returncode == 0:  # files added after 063201a do not exist there
            (tmp / rel).parent.mkdir(parents=True, exist_ok=True)
            (tmp / rel).write_bytes(res.stdout)
    return tmp


@pytest.mark.parametrize("black_border", [False, True])
def test_pinhole_loss_equals_063201a(black_border):
    erayzer = _erayzer()
    cfg = tiny_config("pinhole", black_border=black_border)
    del cfg.model.camera
    torch.manual_seed(0)
    model = erayzer.ERayZer(copy.deepcopy(cfg)).to(DEV).train()
    batch = synthetic_batch(b=2, v=10, circle=black_border)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        old_root = _old_tree(tmp / "old")
        torch.save({"config": cfg, "state": model.state_dict(), "batch": batch}, tmp / "data.pt")
        proc = subprocess.run([sys.executable, "-c", OLD_RUNNER, str(old_root), str(tmp / "data.pt"),
                               str(tmp / "out.pt")], capture_output=True, text=True)
        assert proc.returncode == 0, proc.stderr[-4000:]
        old = torch.load(tmp / "out.pt")
    compute_loss = load_compute_loss()
    b = {k: v.to(DEV) for k, v in batch.items()}
    torch.manual_seed(0)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        res = model(b, iter=0)
        new_loss = compute_loss(res, b, cfg, edict(), step=0).loss.float().cpu()
    diff = float((new_loss - old.loss).abs())
    render_diff = float((res.render.float().cpu() - old.render).abs().max())
    report(f"pinhole_unchanged[black_border={black_border}]",
           dict(loss_old=float(old.loss), loss_new=float(new_loss), abs_diff=diff, render_max_diff=render_diff,
                bit_identical=bool(diff == 0.0 and render_diff == 0.0)))
    assert diff <= 1e-6 * max(1.0, abs(float(old.loss))), (float(old.loss), float(new_loss))
    assert render_diff <= 1e-6


# ----------------------------------------------------------------------------- 10


def _psnr(render, target, mask):
    err = (render.float().clamp(0, 1) - target.float()).pow(2)
    if mask is not None:
        m = mask.float().expand_as(err)
        mse = (err * m).sum() / m.sum().clamp_min(1)
    else:
        mse = err.mean()
    return float(-10 * torch.log10(mse.clamp_min(1e-10)))


def test_step0_kb_prior_matches_pinhole():
    erayzer = _erayzer()
    cfg = load_config("erayzer_train_tartanair.yaml")
    ckpt = Path(str(cfg.training.resume_ckpt))
    archive = Path(str(cfg.dataset.eval_path))
    if not ckpt.exists():
        pytest.skip(f"checkpoint not found: {ckpt}")
    if not archive.exists():
        pytest.skip(f"TartanAir sample archive not found: {archive}")
    from training.tartanair_dataset import TartanAirDataset

    ds = TartanAirDataset(str(archive), image_size=256, patch_size=16, num_views=10, num_input_views=5,
                          view_selector=dict(cfg.training.view_selector), camera_name="lcam_fish", is_eval=True)
    batch = {k: (v[None].to(DEV) if torch.is_tensor(v) else v) for k, v in ds[0].items()}
    state = torch.load(ckpt, map_location="cpu")
    state = {k.removeprefix("module."): v for k, v in state.get("model", state).items()}
    out = {}
    for mode in ["pinhole", "kb"]:
        c = copy.deepcopy(cfg)
        c.training.random_split = False
        if mode == "kb":
            c.model.camera = edict(model="kb", prior="pretrained_pinhole")
        model = erayzer.ERayZer(c).to(DEV).eval()
        missing, _ = model.load_state_dict(state, strict=False)
        if mode == "kb":
            assert any(k.startswith("pose_predictor.kb_head.") for k in missing)
            model.pose_predictor.init_kb_head_from_pinhole()
        torch.manual_seed(0)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            res = model(batch, iter=0)
        out[mode] = dict(psnr=_psnr(res.render, res.target_image, res.target_mask),
                         f=float(res.fxfycxcy[0, 0]))
        del model
        torch.cuda.empty_cache()
    delta = out["kb"]["psnr"] - out["pinhole"]["psnr"]
    report("step0_equivalence", dict(psnr_pinhole=out["pinhole"]["psnr"], psnr_kb=out["kb"]["psnr"], delta_db=delta,
                                     f_pinhole_head=out["pinhole"]["f"], f_kb_prior=out["kb"]["f"]))
    # The old head predicts f per input; the prior is the constant f = 1.25 (see
    # docs/kb_camera_head.md). If this fails, compare f_pinhole_head with 1.25.
    assert abs(delta) < 0.1, out


# ----------------------------------------------------------------------------- 11


def _kb_model(seed=0, schedule=None):
    erayzer = _erayzer()
    ch = setup_imports().camera_head
    torch.manual_seed(seed)
    model = erayzer.ERayZer(tiny_config("kb", schedule=schedule)).to(DEV).train()
    pe = model.pose_predictor
    raw = ch.raw_from_kb(math.radians(40.0), torch.tensor([0.05, -0.02, 0.01, -0.005], dtype=torch.float64),
                         pe.kb_theta_min, pe.kb_theta_max, pe.kb_k_bound).float()
    with torch.no_grad():
        pe.kb_head.last.bias.copy_(raw)  # off the prior
    return model


@pytest.mark.parametrize("route", ["tokens", "placement", "render"])
def test_gradients_reach_all_raw_outputs(route):
    model = _kb_model()
    model.kb_grad_routes = {route}
    batch = synthetic_batch(b=2, v=10, device=DEV)
    res = model(batch, iter=0)
    res.camera_raw.retain_grad()
    loss = (res.render - res.target_image).pow(2).mean()
    loss.backward()
    g = res.camera_raw.grad
    report(f"gradients[{route}]", dict(raw_grad_abs=g.abs().mean(dim=0).tolist()))
    assert bool(torch.isfinite(g).all()), g
    assert bool((g.abs().sum(dim=0) > 0).all()), (route, g)


# ----------------------------------------------------------------------------- 12


def test_no_nan_in_20_bf16_steps():
    model = _kb_model()
    compute_loss = load_compute_loss()
    cfg = tiny_config("kb")
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    losses, thetas = [], []
    for step in range(20):
        batch = synthetic_batch(b=2, v=10, seed=step, device=DEV)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            res = model(batch, iter=step)
            metrics = compute_loss(res, batch, cfg, edict(), step=step)
        opt.zero_grad(set_to_none=True)
        metrics.loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(float(metrics.loss))
        thetas.append(math.degrees(float(res.theta_e.mean())))
        assert math.isfinite(losses[-1]), (step, losses)
    params_finite = all(bool(torch.isfinite(p).all()) for p in model.parameters())
    report("bf16_20_steps", dict(loss_first=losses[0], loss_last=losses[-1], theta_e_first=thetas[0],
                                 theta_e_last=thetas[-1], params_finite=params_finite))
    assert params_finite
