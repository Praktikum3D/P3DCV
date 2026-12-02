"""[P3DCV-KB] Shared helpers for the KB camera head tests (imported as kb_helpers;
not named conftest.py so that it does not clash with tests/gsplat_kb/conftest.py).

* CPU tests (*_cpu.py) run without a GPU, xformers or gsplat: missing packages
  are stubbed, the xformers attention by torch's scaled_dot_product_attention.
* CUDA tests (*_cuda.py) need a GPU and our gsplat fork; slurm/test_kb_head.sh
  installs it and runs them. They skip without CUDA.
* Configs are read with PyYAML if it is installed, else with a small fallback
  reader that covers our config files (mappings, scalars, block lists, flow
  lists of scalars, comments).
* Sources of commit 063201a (before the KB head) come from $KB_HEAD_OLD_CODE
  (a directory prepared by slurm/test_kb_head.sh) or from `git show`.
"""

import importlib
import importlib.util
import json
import math
import os
import subprocess
import sys
import types
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from easydict import EasyDict as edict

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

OLD_REV = "063201a"

requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="needs a CUDA device and the gsplat fork (slurm/test_kb_head.sh)"
)


# ----------------------------------------------------------------------------- imports


def _stub(name, attrs=()):
    try:
        importlib.import_module(name)
    except Exception:
        module = types.ModuleType(name)
        for a in attrs:
            setattr(module, a, None)
        sys.modules[name] = module


def _sdpa_memory_efficient_attention(q, k, v, attn_bias=None, p=0.0, op=None):
    assert attn_bias is None
    out = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), dropout_p=p)
    return out.transpose(1, 2)


def setup_imports():
    """Import erayzer_core, stubbing what is missing on this machine."""
    for name, attrs in [("gsplat", ["rasterization"]), ("cv2", []), ("videoio", []),
                        ("plyfile", ["PlyData", "PlyElement"]), ("matplotlib", [])]:
        _stub(name, attrs)
    _stub("xformers")
    _stub("xformers.ops")
    xops = sys.modules["xformers.ops"]
    if getattr(xops, "memory_efficient_attention", None) is None:
        xops.memory_efficient_attention = _sdpa_memory_efficient_attention
        xops.fmha = types.SimpleNamespace(flash=types.SimpleNamespace(FwOp=None, BwOp=None))
    if not hasattr(sys.modules["xformers"], "ops"):
        sys.modules["xformers"].ops = xops
    import erayzer_core  # noqa: F401

    return types.SimpleNamespace(
        erayzer=importlib.import_module("erayzer_core.model.erayzer"),
        camera_head=importlib.import_module("erayzer_core.model.camera_head"),
        camera_utils=importlib.import_module("erayzer_core.utils.camera_utils"),
    )


def load_compute_loss(train_path=REPO_ROOT / "train.py"):
    """train.compute_loss on its own (train.py imports the datasets, PIL, yaml, ...)."""
    import ast
    from typing import Dict

    src = Path(train_path).read_text()
    fn = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "compute_loss")
    ns = {"torch": torch, "F": F, "edict": edict, "Dict": Dict}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(train_path), "exec"), ns)
    return ns["compute_loss"]


# ----------------------------------------------------------------------------- configs


def _strip_comment(line):
    out, quote = [], None
    for i, ch in enumerate(line):
        if ch in "'\"":
            quote = None if quote == ch else (quote or ch)
        if ch == "#" and quote is None and (i == 0 or line[i - 1] in " \t"):
            break
        out.append(ch)
    return "".join(out).rstrip()


def _scalar(text):
    t = text.strip()
    if t in ("", "~", "null", "Null", "NULL"):
        return None
    if t in ("true", "True"):
        return True
    if t in ("false", "False"):
        return False
    if t.startswith("[") and t.endswith("]"):
        inner = t[1:-1].strip()
        return [] if not inner else [_scalar(x) for x in inner.split(",")]
    if len(t) >= 2 and t[0] == t[-1] and t[0] in "'\"":
        return t[1:-1]
    for cast in (int, float):
        try:
            return cast(t)
        except ValueError:
            pass
    return t


def _block(lines, i, indent):
    if lines[i][1].startswith("- "):
        out = []
        while i < len(lines) and lines[i][0] == indent and lines[i][1].startswith("- "):
            content = lines[i][1][2:]
            sub = [(indent + 2, content)]
            j = i + 1
            while j < len(lines) and lines[j][0] > indent:
                sub.append(lines[j])
                j += 1
            if ":" in content and not content.strip().startswith("["):
                out.append(_block(sub, 0, indent + 2)[0])
            else:
                out.append(_scalar(content))
            i = j
        return out, i
    out = {}
    while i < len(lines) and lines[i][0] == indent:
        key, _, rest = lines[i][1].partition(":")
        if rest.strip() == "":
            if i + 1 < len(lines) and lines[i + 1][0] > indent:
                value, i = _block(lines, i + 1, lines[i + 1][0])
            else:
                value, i = None, i + 1
        else:
            value, i = _scalar(rest), i + 1
        out[key.strip()] = value
    return out, i


def load_yaml(path):
    try:
        import yaml

        with open(path, "r", encoding="utf-8") as handle:
            return yaml.safe_load(handle)
    except ImportError:
        pass
    lines = []
    for raw in Path(path).read_text().splitlines():
        text = _strip_comment(raw)
        if text.strip():
            lines.append((len(text) - len(text.lstrip(" ")), text.strip()))
    return _block(lines, 0, lines[0][0])[0]


def to_edict(value):
    if isinstance(value, dict):
        return edict({k: to_edict(v) for k, v in value.items()})
    if isinstance(value, list):
        return [to_edict(v) for v in value]
    return value


def load_config(name):
    return to_edict(load_yaml(REPO_ROOT / "config" / name))


def tiny_config(camera_model="pinhole", schedule=None, black_border=False, image_size=32, patch=8):
    """A small ERayZer config (d = 64, 2 + 2 layers) for fast tests."""
    cfg = edict(
        inference=False,
        model=edict(
            image_tokenizer=edict(image_size=image_size, patch_size=patch, in_channels=3),
            input_with_pe=True,
            target_image=edict(height=image_size, width=image_size),
            transformer=edict(dict(d=64, d_head=16, encoder_n_layer=2, encoder_geom_n_layer=2, special_init=True,
                                   depth_init=True, use_qk_norm=True)),
            pose_latent=edict(length=1, canonical="middle", mode="pairwise"),
            gaussians=edict(sh_degree=0, range_setting=edict(far=8, near=0, type="linear_depth"),
                            upsampler=edict(upsample_factor=1)),
            gs_per_pixel_sqrt=1,
            hard_pixelalign=True,
            use_gsplat=True,
            near_plane=0.05,
            black_border_mask=edict(enabled=black_border, threshold=0.01, margin=1),
            camera=edict(model=camera_model),
        ),
        training=edict(num_views=10, num_input_views=5, num_target_views=5, random_split=False,
                       grad_checkpoint_every=1, freeze_focal_steps=0,
                       camera_reg=edict(mono_weight=1.0, mono_eps=0.05, prior_weight_start=1e-2,
                                        prior_weight_end=1e-4, prior_decay_steps=100)),
    )
    if schedule is not None:
        cfg.training.camera_schedule = [edict(s) for s in schedule]
    return cfg


def synthetic_batch(b=1, v=10, size=32, seed=0, device="cpu", circle=False):
    """Random images (optionally with a black outside of an inscribed circle)."""
    g = torch.Generator().manual_seed(seed)
    img = 0.15 + 0.7 * torch.rand(b, v, 3, size, size, generator=g)
    if circle:
        yy, xx = torch.meshgrid(torch.arange(size) + 0.5, torch.arange(size) + 0.5, indexing="ij")
        inside = (xx - size / 2) ** 2 + (yy - size / 2) ** 2 <= (size / 2) ** 2
        img = img * inside
    return {
        "image": img.to(device),
        "fxfycxcy": torch.tensor([0.5, 0.5, 0.5, 0.5]).expand(b, v, 4).clone().to(device),
        "c2w": torch.eye(4).expand(b, v, 4, 4).clone().to(device),
        "index": torch.zeros(b, v, 2, dtype=torch.long).to(device),
        "gt_radial_coeffs": torch.zeros(b, v, 4).to(device),
        "camera_family": torch.zeros(b, dtype=torch.long).to(device),
    }


# ----------------------------------------------------------------------------- stand-in renderer


class FakeRenderer(torch.nn.Module):
    """Differentiable CPU stand-in for the gsplat renderer. The image depends on
    the Gaussians and on the camera (fxfycxcy, radial_coeffs), so every gradient
    route can be checked without gsplat."""

    def __init__(self, real):
        super().__init__()
        self.gaussians_model = real.gaussians_model
        self.calls = []

    def forward(self, xyz, features, scaling, rotation, opacity, height, width, C2W, fxfycxcy,
                deferred=True, camera_model="pinhole", radial_coeffs=None):
        self.calls.append(edict(camera_model=camera_model, radial_coeffs=radial_coeffs, fxfycxcy=fxfycxcy,
                                opacity=opacity, xyz=xyz))
        b, v = C2W.shape[:2]
        val = (torch.sigmoid(opacity) * features[:, :, 0, :] * torch.tanh(xyz.sum(-1, keepdim=True))).mean(1)
        cam = 0.05 * fxfycxcy.sum(-1)  # [b, v]; fxfycxcy is in pixels here
        if radial_coeffs is not None:
            cam = cam + radial_coeffs.sum(-1)
        img = val[:, None, :, None, None] * (1 + 0.1 * torch.sin(cam))[..., None, None, None]
        return edict(render=img.expand(b, v, 3, height, width))


# ----------------------------------------------------------------------------- old code / reports


def old_source(rel_path):
    """Text of rel_path at commit 063201a, or pytest.skip with the reason."""
    root = os.environ.get("KB_HEAD_OLD_CODE")
    if root:
        path = Path(root) / rel_path
        if path.exists():
            return path.read_text()
        pytest.skip(f"{rel_path} not found in $KB_HEAD_OLD_CODE={root}")
    try:
        res = subprocess.run(["git", "-C", str(REPO_ROOT), "show", f"{OLD_REV}:{rel_path}"],
                             capture_output=True, text=True, check=True)
    except Exception as exc:  # no git, or not a checkout
        pytest.skip(f"cannot read {rel_path} at {OLD_REV}: set KB_HEAD_OLD_CODE or run in a git checkout ({exc})")
    return res.stdout


def load_old_erayzer_module():
    """erayzer_core/model/erayzer.py at 063201a, loaded as a sibling module of the
    current package (its relative imports use the current helper modules)."""
    setup_imports()
    name = "erayzer_core.model._erayzer_063201a"
    if name in sys.modules:
        return sys.modules[name]
    tmp = Path(os.environ.get("TMPDIR", "/tmp")) / "kb_head_old_063201a"
    tmp.mkdir(parents=True, exist_ok=True)
    path = tmp / "erayzer_063201a.py"
    path.write_text(old_source("erayzer_core/model/erayzer.py"))
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def report(name, data):
    """Append a result line to $KB_HEAD_REPORT (if set) and print it."""
    line = json.dumps({"test": name, **data}, default=float)
    print(line)
    path = os.environ.get("KB_HEAD_REPORT")
    if path:
        with open(path, "a") as f:
            f.write(line + "\n")


DEG = math.pi / 180.0
