"""[P3DCV-3DGEER] Check the public 3DGEER renderer against our gsplat KB fork on the same scene.

Both builds install as the package `gsplat`, so this runs in two processes:

  python scripts/check_3dgeer_kb.py --phase kb   --out /tmp/x.pt   # with the gsplat KB fork installed
  python scripts/check_3dgeer_kb.py --phase geer --out /tmp/x.pt   # with the 3DGEER build installed

Phase kb renders a fixed random Gaussian scene with a KB camera (k1..k4 != 0) through
render_opencv_cam_gsplat(camera_model="kb") and saves scene + images. Phase geer renders the same
scene through render_opencv_cam_geer_kb and reports:
  * the image difference inside 80 degrees off axis (3DGEER is exact ray-Gaussian, gsplat-KB is the
    projected-Gaussian approximation: close, not identical; a wrong camera convention gives a large
    error or a mirrored / scaled image), saved side by side as a PNG;
  * the pose gradient (must be non-zero) and a finite-difference check of it along a small rotation
    and translation;
  * that intrinsics / k1..k4 get no gradient (expected with this build);
  * peak GPU memory and the time of one render + backward of 5 views at 256 px.
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "erayzer_core"))

from erayzer_core.model import gaussians_renderer as gr  # noqa: E402

SIZE = 256
VIEWS = 5
N = 60000
K = [0.03, -0.01, 0.002, -0.0003]


def scene(device):
    g = torch.Generator().manual_seed(0)
    # Gaussians on a sphere shell around the origin (cameras near the origin look at them),
    # covering up to ~100 deg off axis so the >90 deg rim is exercised too.
    d = torch.randn(N, 3, generator=g)
    d = d / d.norm(dim=-1, keepdim=True)
    d[:, 2] = d[:, 2].abs() * 1.5 - 0.3
    d = d / d.norm(dim=-1, keepdim=True)
    xyz = d * (2.0 + torch.rand(N, 1, generator=g) * 2.0)
    quats = torch.randn(N, 4, generator=g)
    quats = quats / quats.norm(dim=-1, keepdim=True)
    scales = torch.rand(N, 3, generator=g) * 0.04 + 0.01
    opacity = torch.rand(N, 1, generator=g) * 0.5 + 0.4
    feats = torch.zeros(N, 4, 3)  # sh degree 1
    feats[:, 0] = (torch.rand(N, 3, generator=g) - 0.5) / 0.28209479177387814
    feats[:, 1:] = torch.randn(N, 3, 3, generator=g) * 0.1
    c2w = torch.eye(4).repeat(VIEWS, 1, 1)
    for i in range(VIEWS):
        a = 0.08 * (i - 2)
        c2w[i, :3, :3] = torch.tensor([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])
        c2w[i, :3, 3] = torch.tensor([0.05 * (i - 2), 0.02 * i, -0.1])
    f = SIZE / 2 / 1.7  # radius of the image half-width at theta ~ 97 deg (equidistant part)
    fxfycxcy = torch.tensor([f, f * 1.01, SIZE / 2 + 1.5, SIZE / 2 - 2.0]).repeat(VIEWS, 1)
    rc = torch.tensor(K).repeat(VIEWS, 1)
    t = lambda x: x.to(device)  # noqa: E731
    return dict(xyz=t(xyz), quats=t(quats), scales=t(scales), opacity=t(opacity), feats=t(feats),
                c2w=t(c2w), fxfycxcy=t(fxfycxcy), rc=t(rc))


def pc_of(s):
    return SimpleNamespace(get_xyz=s["xyz"], get_rotation=s["quats"], get_scaling=s["scales"],
                           get_opacity=s["opacity"], get_features=s["feats"])


def theta_map(fxfycxcy, rc):
    """Incidence angle of every pixel (KB unprojection, Newton), [v, H, W]."""
    from utils import camera_utils
    y, x = torch.meshgrid(torch.arange(SIZE), torch.arange(SIZE), indexing="ij")
    out = []
    for j in range(fxfycxcy.shape[0]):
        f = fxfycxcy[j].double().cpu()
        p = torch.stack([(x + 0.5 - f[2]) / f[0], (y + 0.5 - f[3]) / f[1]], -1).reshape(1, -1, 2).double()
        d, _ = camera_utils.kb_unproject(p, rc[j].double().cpu()[None, None], max_theta=math.pi * 0.99)
        out.append(torch.acos(d[0, :, 2].clamp(-1, 1)).reshape(SIZE, SIZE))
    return torch.stack(out)


def render_kb(s):
    return gr.render_opencv_cam_gsplat(pc_of(s), SIZE, SIZE, s["c2w"], s["fxfycxcy"], 1, near_plane=0.01,
                                       camera_model="kb", radial_coeffs=s["rc"])["render"]


def render_geer(s, c2w=None):
    return gr.render_opencv_cam_geer_kb(pc_of(s), SIZE, SIZE, s["c2w"] if c2w is None else c2w, s["fxfycxcy"], 1,
                                        near_plane=0.01, radial_coeffs=s["rc"])["render"]


def fd_report(name, render_fn, s, target, mask=None):
    """Directional derivatives of a smooth loss: analytic (autograd) vs central finite differences
    at several step sizes, for a shift of all Gaussians and for two pose entries."""
    ok = True
    c2w = s["c2w"].clone().requires_grad_(True)
    xyz = s["xyz"].clone().requires_grad_(True)
    w = torch.ones_like(target[:, :1]) if mask is None else mask[:, None].to(target)
    loss = (((render_fn(dict(s, xyz=xyz), c2w) - target) ** 2) * w).mean()
    loss.backward()

    def L(**kw):
        with torch.no_grad():
            s2 = dict(s, **{k: v for k, v in kw.items() if k != "c2w"})
            return float((((render_fn(s2, kw.get("c2w", s["c2w"])) - target) ** 2) * w).mean())
    cases = [("all Gaussians +x", float(xyz.grad[:, 0].sum()), lambda e: dict(xyz=s["xyz"] + torch.tensor([e, 0, 0], device=xyz.device)))]
    for label, idx in [("c2w t_x view 1", (1, 0, 3)), ("c2w t_z view 3", (3, 2, 3)), ("c2w R_02 view 2", (2, 0, 2))]:
        def mk(e, idx=idx):
            c = s["c2w"].clone(); c[idx] += e
            return dict(c2w=c)
        cases.append((label, float(c2w.grad[idx]) if c2w.grad is not None else float("nan"), mk))
    for label, an, mk in cases:
        fds = []
        for eps in (1e-3, 4e-3, 1.6e-2):
            fds.append((L(**mk(eps)) - L(**mk(-eps))) / (2 * eps))
        rel = abs(fds[1] - an) / max(abs(fds[1]), abs(an), 1e-12)
        print("[%s] %-18s analytic % .4e | FD eps 1e-3 % .4e, 4e-3 % .4e, 1.6e-2 % .4e | rel err %.2f" % (
            name, label, an, *fds, rel))
        ok = ok and rel < 0.3
    return ok


def axis_angle(w):
    th = w.norm() + 1e-12
    k = w / th
    Kx = torch.zeros(3, 3, device=w.device)
    Kx[0, 1], Kx[0, 2], Kx[1, 0], Kx[1, 2], Kx[2, 0], Kx[2, 1] = -k[2], k[1], k[2], -k[0], -k[1], k[0]
    return torch.eye(3, device=w.device) + torch.sin(th) * Kx + (1 - torch.cos(th)) * Kx @ Kx


def perturbed(c2w, delta):
    """c2w of every view moved by delta = (translation, axis-angle) in camera coordinates."""
    T = torch.eye(4, device=c2w.device).clone()
    T = torch.cat([torch.cat([axis_angle(delta[3:]), delta[:3, None]], 1), T[3:]], 0)
    return c2w @ T


def pose_recovery(name, render_fn, s, mask=None, steps=150):
    """Smooth gradient test: smoother scene (fewer, larger Gaussians), the target is the renderer's own
    image at the true pose, the pose starts off by delta0; (1) directional derivative along delta0,
    autograd vs finite differences; (2) Adam on delta with the analytic gradient must bring it back."""
    with torch.no_grad():
        target = render_fn(s, s["c2w"])
    w = torch.ones_like(target[:, :1]) if mask is None else mask[:, None].to(target)
    delta0 = torch.tensor([0.03, -0.02, 0.04, 0.02, -0.03, 0.015], device=target.device)
    L = lambda d: (((render_fn(s, perturbed(s["c2w"], d)) - target) ** 2) * w).mean()  # noqa: E731
    d = delta0.clone().requires_grad_(True)
    loss = L(d)
    loss.backward()
    an = float(d.grad @ delta0) / float(delta0.norm())
    u = delta0 / delta0.norm()
    fds = []
    with torch.no_grad():
        for eps in (2e-3, 8e-3):
            fds.append(float(L(delta0 + eps * u) - L(delta0 - eps * u)) / (2 * eps))
    rel = abs(fds[0] - an) / max(abs(fds[0]), abs(an), 1e-12)
    print("[%s] smooth scene: loss %.5f, d loss/d|delta| analytic %.4e, FD %.4e / %.4e (rel err %.2f)" % (
        name, float(loss), an, fds[0], fds[1], rel))
    d = delta0.clone().requires_grad_(True)
    opt = torch.optim.Adam([d], lr=2e-3)
    for _ in range(steps):
        opt.zero_grad()
        L(d).backward()
        opt.step()
    with torch.no_grad():
        final = float(L(d))
    print("[%s] pose recovery: |t err| %.4f -> %.4f, |rot err| %.2f -> %.2f deg, loss %.5f -> %.5f" % (
        name, float(delta0[:3].norm()), float(d[:3].norm()), math.degrees(float(delta0[3:].norm())),
        math.degrees(float(d[3:].norm())), float(loss), final))
    return rel < 0.3 and float(d.norm()) < 0.3 * float(delta0.norm())


def smooth_scene(device):
    s = scene(device)
    g = torch.Generator().manual_seed(1)
    keep = torch.randperm(N, generator=g)[:8000].to(device)
    s = dict(s, **{k: s[k][keep] for k in ("xyz", "quats", "scales", "opacity", "feats")})
    s["scales"] = s["scales"] * 3.0
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["kb", "geer"], required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    dev = torch.device("cuda")
    s = scene(dev)
    if args.phase == "kb":
        with torch.no_grad():
            img = render_kb(s)
        torch.save({"kb": img.cpu()}, args.out)
        print("kb render", tuple(img.shape), "mean %.4f" % float(img.mean()))
        # reference: how well finite differences agree with autograd for the gsplat KB fork
        kb_fn = lambda s2, c: gr.render_opencv_cam_gsplat(pc_of(s2), SIZE, SIZE, c, s2["fxfycxcy"], 1, near_plane=0.01,
                                                          camera_model="kb", radial_coeffs=s2["rc"])["render"]  # noqa: E731
        fd_report("gsplat-KB", kb_fn, s, img.detach() * 0.9 + 0.05)
        th = theta_map(s["fxfycxcy"], s["rc"]).to(dev)
        ss = smooth_scene(dev)
        pose_recovery("gsplat-KB", kb_fn, ss, mask=th < math.radians(80))
        return

    ref = torch.load(args.out)["kb"].to(dev)
    with torch.no_grad():
        img = render_geer(s)
    th = theta_map(s["fxfycxcy"], s["rc"]).to(dev)
    print("max theta in the image %.1f deg" % math.degrees(float(th.max())))
    ok = True
    for lo, hi in [(0, 40), (40, 80), (80, 89), (91, 180)]:
        m = (th >= math.radians(lo)) & (th < math.radians(hi))
        if not bool(m.any()):
            continue
        diff = (img - ref).abs().mean(1)[m]
        print("theta %3d-%3d deg: %6d px, mean |geer - gsplatKB| %.4f, geer mean %.3f, kb mean %.3f" % (
            lo, hi, int(m.sum()), float(diff.mean()), float(img.mean(1)[m].mean()), float(ref.mean(1)[m].mean())))
        if hi <= 80 and float(diff.mean()) > 0.08:
            ok = False
    # same picture, not mirrored / shifted: correlation inside 80 deg
    m = th < math.radians(80)
    a, b = img.mean(1)[m], ref.mean(1)[m]
    corr = float(((a - a.mean()) * (b - b.mean())).mean() / (a.std() * b.std()))
    print("correlation geer vs gsplat-KB inside 80 deg: %.3f" % corr)
    ok = ok and corr > 0.8
    try:
        import torchvision
        grid = torch.cat([ref, img, (img - ref).abs() * 4], dim=3).clamp(0, 1)
        out_png = args.out.replace(".pt", ".png")
        torchvision.utils.save_image(grid, out_png, nrow=1)
        print("saved", out_png, "(rows: views; columns: gsplat-KB, 3DGEER, 4x |diff|)")
    except Exception as e:  # noqa: BLE001
        print("no png:", e)

    # gradients
    torch.cuda.reset_peak_memory_stats()
    c2w = s["c2w"].clone().requires_grad_(True)
    f = s["fxfycxcy"].clone().requires_grad_(True)
    rc = s["rc"].clone().requires_grad_(True)
    xyz = s["xyz"].clone().requires_grad_(True)
    s2 = dict(s, xyz=xyz, fxfycxcy=f, rc=rc)
    target = ref.detach() * 0.9 + 0.05
    t0 = time.time()
    out = render_geer(s2, c2w)
    loss = ((out - target) ** 2).mean()
    loss.backward()
    torch.cuda.synchronize()
    dt = time.time() - t0
    gpose = c2w.grad.abs().sum().item()
    print("loss %.5f; |dL/dc2w| %.3e, |dL/dxyz| %.3e, dL/dfxfycxcy %s, dL/dk %s" % (
        float(loss), gpose, xyz.grad.abs().sum().item(),
        "None" if f.grad is None else "%.3e" % f.grad.abs().sum().item(),
        "None" if rc.grad is None else "%.3e" % rc.grad.abs().sum().item()))
    ok = ok and gpose > 0
    print("render+backward of %d views at %d px, %d Gaussians: %.2fs, peak %.2f GB" % (
        VIEWS, SIZE, N, dt, torch.cuda.max_memory_allocated() / 2**30))

    with torch.no_grad():
        again = render_geer(s)
    print("3DGEER determinism: max |render - render again| %.2e" % float((again - img).abs().max()))
    geer_fn = lambda s2, c: render_geer(s2, c)  # noqa: E731
    in80 = th < math.radians(80)
    ok = pose_recovery("3DGEER", geer_fn, smooth_scene(dev), mask=in80) and ok
    print("CHECK", "PASSED" if ok else "FAILED")
    return
    # finite differences of the pose gradient (translation x and rotation about y of view 1)
    def L(c):
        with torch.no_grad():
            return float(((render_geer(s, c) - target) ** 2).mean())
    for name, idx, eps in [("t_x view 1", (1, 0, 3), 2e-3), ("t_z view 3", (3, 2, 3), 2e-3)]:
        cp, cm = s["c2w"].clone(), s["c2w"].clone()
        cp[idx] += eps
        cm[idx] -= eps
        fd = (L(cp) - L(cm)) / (2 * eps)
        an = float(c2w.grad[idx])
        rel = abs(fd - an) / max(abs(fd), abs(an), 1e-12)
        print("pose grad %s: analytic %.4e, finite diff %.4e (rel err %.2f)" % (name, an, fd, rel))
        ok = ok and (rel < 0.3 or max(abs(fd), abs(an)) < 1e-7)
    print("CHECK", "PASSED" if ok else "FAILED")


if __name__ == "__main__":
    main()
