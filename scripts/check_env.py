"""Smoke test for the container environment.

Checks the library versions, renders a few Gaussians on the GPU with both gsplat
builds of the image (the E-RayZer fork and our 3DGEER) and reports which shared files are present. Exits non-zero on failure.
"""

import os
import subprocess
import sys
from pathlib import Path

import torch

PROJECT_DIR = Path(os.environ.get("PROJECT_DIR", "/mnt/projects/p3dcv/anycam"))
PRETRAINED = PROJECT_DIR / "checkpoints" / "pretrained"
GEER_PATH = "/opt/3dgeer"
EXPECTED_FILES = [
    PRETRAINED / "erayzer_multi.pt",
    PRETRAINED / "erayzer_dl3dv.pt",
    PRETRAINED / "imagenet-vgg-verydeep-19.mat",
]


def check_versions() -> None:
    import torchvision
    import xformers

    print(f"python      {sys.version.split()[0]}")
    print(f"torch       {torch.__version__} (CUDA {torch.version.cuda})")
    print(f"torchvision {torchvision.__version__}")
    print(f"xformers    {xformers.__version__}")


def check_gpu() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available inside the container")
    name = torch.cuda.get_device_name(0)
    memory_gb = torch.cuda.get_device_properties(0).total_memory / 1024**3
    print(f"gpu         {name} ({memory_gb:.0f} GB)")


def render_test_scene(geer: bool) -> None:
    """Render a few Gaussians and check the gradient of the focal length.

    The fork passes it back through Ks, 3DGEER through the rays handed in from outside.
    """
    import gsplat
    from gsplat import rasterization

    device = "cuda"
    n = 100
    means = torch.randn(n, 3, device=device) * 0.5 + torch.tensor([0.0, 0.0, 4.0], device=device)
    quats = torch.nn.functional.normalize(torch.randn(n, 4, device=device), dim=-1)
    scales = torch.full((n, 3), 0.1, device=device)
    opacities = torch.full((n,), 0.8, device=device)
    colors = torch.rand(n, 3, device=device)
    viewmats = torch.eye(4, device=device)[None]
    Ks = torch.tensor([[128.0, 0.0, 128.0], [0.0, 128.0, 128.0], [0.0, 0.0, 1.0]], device=device)[None]

    f = torch.tensor(128.0, device=device, requires_grad=True)
    if geer:
        y, x = torch.meshgrid(*[(torch.arange(256, device=device) + 0.5 - 128.0) / f] * 2, indexing="ij")
        rays_d = torch.nn.functional.normalize(torch.stack([x, y, torch.ones_like(x)], dim=-1), dim=-1)[None]
        kwargs = dict(packed=False, with_geer=True, with_eval3d=True,
                      rays_o=torch.zeros_like(rays_d), rays_d=rays_d.contiguous())
    else:
        scale = torch.zeros(3, 3, device=device)
        scale[0, 0] = scale[1, 1] = 1.0
        Ks = Ks * (1 - scale) + f * scale
        kwargs = {}
    image, _, _ = rasterization(means, quats, scales, opacities, colors, viewmats, Ks, 256, 256, **kwargs)
    if not torch.isfinite(image).all() or image.sum() <= 0:
        raise RuntimeError("gsplat rendered an empty or invalid image")
    image.square().mean().backward()
    if f.grad is None or not torch.isfinite(f.grad) or f.grad == 0:
        raise RuntimeError("no gradient for the focal length")
    name = "3dgeer" if geer else "gsplat"
    print(f"{name}      {gsplat.__version__} from {Path(gsplat.__file__).parent} (rendered {tuple(image.shape)})")


def check_renderers() -> None:
    # Both builds are a package named gsplat, so each one needs a process of its own.
    for flag, path in (("--gsplat", ""), ("--geer", GEER_PATH)):
        env = {**os.environ, "PYTHONPATH": path}
        subprocess.run([sys.executable, __file__, flag], env=env, check=True)


def check_files() -> bool:
    ok = True
    for path in EXPECTED_FILES:
        if path.is_file():
            print(f"found       {path} ({path.stat().st_size / 1024**3:.2f} GB)")
        else:
            print(f"MISSING     {path}")
            ok = False
    return ok


def main() -> int:
    if len(sys.argv) > 1:
        render_test_scene(geer=sys.argv[1] == "--geer")
        return 0
    check_versions()
    check_gpu()
    sys.stdout.flush()
    check_renderers()
    files_ok = check_files()
    print("environment OK" if files_ok else "environment OK, but shared files are missing")
    return 0 if files_ok else 1


if __name__ == "__main__":
    sys.exit(main())
