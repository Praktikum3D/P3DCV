"""[P3DCV-3DGEER] The patched 3DGEER build (slurm/3dgeer_angular_tiles.patch) against a brute-force
reference: every pixel ray (our own kb_unproject) against every Gaussian, no tiles, no culling rule but
the near distance, in PyTorch with autograd. Images and gradients (Gaussians, pose and intrinsics) must agree for
small far Gaussians as well as for large ones next to the camera, behind it, and lenses up to 195 deg.
Run with the patched build installed:  python scripts/check_3dgeer_angular.py
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "erayzer_core")]
from erayzer_core.model import gaussians_renderer as gr  # noqa: E402
from utils import camera_utils  # noqa: E402

S, NEAR = 96, 0.2
LENSES = {  # half field of view across the width (deg), k1..k4; the last two were predicted in training
    "60 deg": (30, (0, 0, 0, 0)),
    "120 deg": (60, (0.05, -0.01, 0, 0)),
    "195 deg": (97.5, (0.03, -0.009, 0.002, -0.0002)),
    "strong k, 60 deg": (30, (0.352, -0.367, 0.870, -0.905)),
    "strong k, 120 deg": (60, (0.110, -0.041, 0.042, -0.020)),
}
SCENES = {"small, far": (2.0, 4.0, 0.01, 0.05), "large, near": (0.15, 0.6, 0.05, 0.135), "mixed": (0.15, 3.0, 0.005, 0.135)}


def make(kind, n=400, seed=0):
    g = torch.Generator().manual_seed(seed)
    r0, r1, s0, s1 = SCENES[kind]
    d = F.normalize(torch.randn(n, 3, generator=g), dim=-1)  # all around, also behind the camera
    return dict(
        xyz=d * (r0 + (r1 - r0) * torch.rand(n, 1, generator=g)),
        rot=torch.randn(n, 4, generator=g),
        scale=s0 + (s1 - s0) * torch.rand(n, 3, generator=g) ** 2,
        opacity=0.02 + 0.9 * torch.rand(n, 1, generator=g),
        feats=torch.cat([(torch.rand(n, 1, 3, generator=g) - 0.5) / 0.282, 0.1 * torch.randn(n, 3, 3, generator=g)], 1),
    )


def quat2mat(q):
    w, x, y, z = F.normalize(q, dim=-1).unbind(-1)
    return torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y), 2 * (x * y + w * z), 1 - 2 * (x * x + z * z),
                        2 * (y * z - w * x), 2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1).reshape(-1, 3, 3)


def reference(s, c2w, f, k):
    y, x = torch.meshgrid(torch.arange(S, device=f.device), torch.arange(S, device=f.device), indexing="ij")
    p = torch.stack([(x + 0.5 - f[2]) / f[0], (y + 0.5 - f[3]) / f[1]], -1).reshape(-1, 2)
    d, valid = camera_utils.kb_unproject(p.double(), k.double())
    d = d.float() @ c2w[:3, :3].T
    rel = s["xyz"] - c2w[:3, 3]
    dist = rel.norm(dim=-1)
    order = torch.argsort(dist.detach())
    order = order[dist.detach()[order] > NEAR]
    M = (quat2mat(s["rot"]) / s["scale"][:, None, :]).transpose(1, 2)[order]          # world -> unit sphere
    gro = -(M @ rel[order][:, :, None])[..., 0]                                       # [n, 3]
    grd = F.normalize(torch.einsum("nij,pj->pni", M, d), dim=-1)                       # [p, n, 3]
    e = torch.cross(grd, gro[None].expand_as(grd), dim=-1).square().sum(-1)
    alpha = (s["opacity"][order][None, :, 0] * torch.exp(-0.5 * e)).clamp(max=0.99)
    alpha = alpha * ((alpha >= 1 / 255) & ((grd * gro[None]).sum(-1) < 0)).detach()
    T = torch.cumprod(torch.cat([torch.ones_like(alpha[:, :1]), 1 - alpha], 1), 1)
    col = (gr.eval_sh(1, s["feats"][order].transpose(1, 2), F.normalize(rel[order], dim=-1)) + 0.5).clamp_min(0)
    img = (T[:, :-1] * alpha) @ col + T[:, -1:]
    img = torch.where(valid[:, None], img, torch.ones_like(img))
    return img.T.reshape(3, S, S), valid.reshape(S, S)


def geer(s, c2w, f, k):
    pc = SimpleNamespace(get_xyz=s["xyz"], get_rotation=F.normalize(s["rot"], dim=-1), get_scaling=s["scale"],
                         get_opacity=s["opacity"], get_features=s["feats"])
    return gr.render_opencv_cam_geer_kb(pc, S, S, c2w[None], f[None], 1, near_plane=NEAR, radial_coeffs=k[None])["render"][0]


def pose_tangent(c):
    """Gradient along the 6 rigid motions of the camera. The entries of c2w.grad themselves are not
    comparable: they also hold directions that leave SE(3), which depend on how R is inverted."""
    R, G = c.detach()[:3, :3], c.grad
    A = R.T @ G[:3, :3]
    return torch.stack([A[2, 1] - A[1, 2], A[0, 2] - A[2, 0], A[1, 0] - A[0, 1], *(R.T @ G[:3, 3])])


def main():
    ok = True
    a = 0.3
    c2w0 = torch.tensor([[math.cos(a), 0, math.sin(a), 0.03], [0, 1, 0, -0.02], [-math.sin(a), 0, math.cos(a), 0.05], [0, 0, 0, 1.0]]).cuda()
    target = torch.rand(3, S, S, generator=torch.Generator().manual_seed(3)).cuda()
    for lens, (half, k) in LENSES.items():
        k = torch.tensor(k, dtype=torch.float32).cuda()
        fx = S / 2 / float(camera_utils.kb_psi(torch.tensor(math.radians(half)).cuda(), k))
        f = torch.tensor([fx, fx * 1.01, S / 2 + 0.7, S / 2 - 0.4]).cuda()
        for kind in SCENES:
            out = []
            for fn in (geer, reference):
                s = {n: v.cuda().requires_grad_(True) for n, v in make(kind).items()}
                c = c2w0.clone().requires_grad_(True)
                fi, ki = f.clone().requires_grad_(True), k.clone().requires_grad_(True)
                r = fn(s, c, fi, ki)
                img, valid = r if isinstance(r, tuple) else (r, None)
                ((img - target) ** 2).mean().backward()
                out.append((img.detach(), {**{n: v.grad for n, v in s.items()}, "pose": pose_tangent(c), "fxfycxcy": fi.grad, "k": ki.grad}, valid))
            diff = (out[0][0] - out[1][0]).abs()
            errs = {n: float((g - out[1][1][n]).norm() / out[1][1][n].norm().clamp_min(1e-12)) for n, g in out[0][1].items()}
            good = float(diff.mean()) < 2e-3 and max(errs.values()) < 0.05
            ok &= good
            print("%-18s %-12s image diff mean %.5f max %.3f | valid %.3f | not background %.2f | grad rel err %s  %s" % (
                lens, kind, float(diff.mean()), float(diff.max()), float(out[1][2].float().mean()),
                float((out[1][0].min(0)[0] < 0.99).float().mean()),
                " ".join("%s %.3f" % i for i in errs.items()), "ok" if good else "FAIL"), flush=True)
    # finite differences of the 3DGEER render itself in the half field of view (zoom of fx, fy) and k1..k4; only
    # printed: Gaussians crossing the 1/255 threshold make single differences noisy, the reference above decides
    low = F.interpolate(torch.rand(1, 3, 4, 4, generator=torch.Generator().manual_seed(5)), (S, S), mode="bicubic")[0].cuda()
    for lens, (half, k) in LENSES.items():
        k = torch.tensor(k, dtype=torch.float32).cuda()
        fx = S / 2 / float(camera_utils.kb_psi(torch.tensor(math.radians(half)).cuda(), k))
        f = torch.tensor([fx, fx * 1.01, S / 2 + 0.7, S / 2 - 0.4]).cuda()
        s = {n: v.cuda() for n, v in make("mixed").items()}

        def loss(p):
            fp = torch.cat([f[:2] * torch.exp(p[0]), f[2:]])
            return ((geer(s, c2w0, fp, k + p[1:]).double() - low) ** 2).mean()

        p = torch.zeros(5).cuda().requires_grad_(True)
        loss(p).backward()
        tm = math.radians(half)
        fd = []
        for i in range(5):
            e = torch.zeros(5).cuda()
            e[i] = 4e-3 if i == 0 else 4e-3 / tm ** (2 * i)
            with torch.no_grad():
                fd.append(float((loss(e) - loss(-e)) / (2 * e[i])))
        print("%-18s d loss / d (zoom, k1..k4): returned %s | finite differences %s" % (
            lens, " ".join("%+.2e" % v for v in p.grad.tolist()), " ".join("%+.2e" % v for v in fd)), flush=True)
    print("ANGULAR CHECK", "PASSED" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
