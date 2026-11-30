"""Building the scene with a camera handed in from outside, `ERayZer.forward(fxfycxcy_override=...)`.

Refining the camera of a finished scene and rendering it again costs one to two decibel on every
test camera, however much closer to the truth the new camera is, because the Gaussians are pixel
aligned under the camera that built them. The open question is therefore not what the refined camera
does to a frozen scene but what it does to a scene built with it, and answering it needs the forward
pass to accept a camera instead of only predicting one.

Every training run and every evaluation of this project goes through that forward pass, so the
property this file exists for is a negative one and it is checked with `torch.equal` and never with a
tolerance:

* without the argument the forward pass is the forward pass it was, and
* with the PREDICTED camera as the argument it is the same pass again, bit for bit, which is what
  shows the substitution happens where the prediction is consumed rather than somewhere that merely
  looks similar. The negative control next to it is the same pass with a camera that moved.

The attention of this model wants compute capability 8.0 and the GPU here is 7.5, so the xformers
call is replaced by the equivalent PyTorch one for the duration of a test. It sits far upstream of
the intrinsics and is identical in both passes of a comparison, so it changes nothing the file
claims; what it buys is that the real `ERayZer.forward` runs at all, rather than a stub of it.

Run from the repository root:
    pytest tests/test_rebuild_with_refined.py
"""

import inspect
import os
import sys

import pytest
import torch
import yaml
from easydict import EasyDict as edict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import xformers.ops as xops  # noqa: E402

from erayzer_core.model.erayzer import ERayZer, replace_intrinsics  # noqa: E402

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG = os.path.join(REPO_ROOT, "config", "erayzer_train_tartanair.yaml")

needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="the renderer is CUDA only")


def _sdpa(query, key, value, attn_bias=None, p=0.0, op=None, scale=None):
    """`xops.memory_efficient_attention` in plain PyTorch, see the module docstring."""
    q, k, v = (t.transpose(1, 2) for t in (query, key, value))
    return torch.nn.functional.scaled_dot_product_attention(q, k, v).transpose(1, 2)


@pytest.fixture
def pytorch_attention(monkeypatch):
    monkeypatch.setattr(xops, "memory_efficient_attention", _sdpa)


def small_config(camera_model):
    """The real config cut down until one forward pass fits on a small GPU, model untouched."""
    with open(CONFIG, encoding="utf-8") as handle:
        config = edict(yaml.safe_load(handle))
    config.inference = False
    config.model.image_tokenizer.image_size = 64
    config.model.image_tokenizer.patch_size = 16
    config.model.target_image.height = 64
    config.model.target_image.width = 64
    config.model.transformer.d = 64
    config.model.transformer.d_head = 32
    config.model.transformer.encoder_n_layer = 2
    config.model.transformer.encoder_geom_n_layer = 2
    config.model.transformer.decoder_n_layer = 2
    config.model.camera_model = camera_model
    config.model.renderer = "geer"
    config.model.geer_tile_mode = "projection"
    config.training.random_split = False
    config.training.grad_checkpoint_every = 1
    return config


def build(camera_model, device):
    torch.manual_seed(1234)
    return ERayZer(small_config(camera_model)).to(device).eval()


def batch(device, views=10, size=64):
    generator = torch.Generator(device="cpu").manual_seed(7)
    image = torch.rand(1, views, 3, size, size, generator=generator).to(device)
    c2w = torch.eye(4).repeat(1, views, 1, 1).clone()
    c2w[0, :, 0, 3] = torch.linspace(0.0, 0.4, views)
    return {
        "image": image,
        "c2w": c2w.to(device),
        "index": torch.zeros(1, views, 2, dtype=torch.long, device=device),
        "data_mask": torch.ones(1, views, 1, size, size, device=device),
    }


def tensors(result):
    """Every tensor a caller of `forward` can read, flat, so a comparison can cover all of them."""
    out = {}
    for key, value in result.items():
        if torch.is_tensor(value):
            out[key] = value
        elif key == "gaussians":
            for index, cloud in enumerate(value):
                out[f"gaussians.{index}.xyz"] = cloud._xyz
                out[f"gaussians.{index}.features"] = cloud.get_features
                out[f"gaussians.{index}.scaling"] = cloud._scaling
                out[f"gaussians.{index}.rotation"] = cloud._rotation
                out[f"gaussians.{index}.opacity"] = cloud._opacity
    return out


def equal_everywhere(first, second):
    """The keys and every tensor under them, bitwise. Returns the keys that differ."""
    assert sorted(first) == sorted(second)
    return [key for key in sorted(first) if not torch.equal(first[key], second[key])]


# --- the argument itself ------------------------------------------------------------------------


def test_the_override_is_optional_and_off_by_default():
    """The signature, because an argument without a default would change every caller at once."""
    parameters = inspect.signature(ERayZer.forward).parameters
    assert "fxfycxcy_override" in parameters
    assert parameters["fxfycxcy_override"].default is None
    # And it is the last parameter, so every positional call that existed still means what it meant.
    assert list(parameters)[-1] == "fxfycxcy_override"


def test_replace_intrinsics_takes_both_layouts_of_the_predicted_camera():
    """[b, v, d] as the forward pass holds them and [b*v, d] as `result.fxfycxcy` returns them."""
    predicted = torch.arange(2 * 3 * 5, dtype=torch.float32).reshape(2, 3, 5)
    stacked = predicted.reshape(6, 5) * 2.0
    assert torch.equal(
        replace_intrinsics(stacked, predicted, 2, 3), stacked.reshape(2, 3, 5)
    )
    assert torch.equal(
        replace_intrinsics(predicted * 2.0, predicted, 2, 3), predicted * 2.0
    )


def test_replace_intrinsics_refuses_a_camera_of_the_wrong_shape():
    """A broadcast would be a different camera per view without looking like one."""
    predicted = torch.zeros(1, 4, 5)
    with pytest.raises(ValueError):
        replace_intrinsics(torch.zeros(1, 1, 5), predicted, 1, 4)  # one view for four
    with pytest.raises(ValueError):
        replace_intrinsics(torch.zeros(1, 4, 4), predicted, 1, 4)  # no alpha
    with pytest.raises(ValueError):
        replace_intrinsics(torch.zeros(1, 4, 6), predicted, 1, 4)  # one parameter too many
    with pytest.raises(ValueError):
        replace_intrinsics(torch.zeros(5, 5), predicted, 1, 4)     # the wrong view count, flat
    with pytest.raises(TypeError):
        replace_intrinsics([[0.0] * 5] * 4, predicted, 1, 4)


def test_replace_intrinsics_takes_the_dtype_of_the_prediction():
    """Under autocast the predicted intrinsics are bf16, and the override must not change that.

    A float32 override would otherwise alter the dtype of the rays, the Gaussian centres and the
    render all at once, which would be a second difference on top of the camera and would show up
    in a comparison as if the camera had caused it.
    """
    predicted = torch.zeros(1, 2, 4, dtype=torch.bfloat16)
    out = replace_intrinsics(torch.ones(1, 2, 4, dtype=torch.float32), predicted, 1, 2)
    assert out.dtype == torch.bfloat16 and out.device == predicted.device


# --- the forward pass ---------------------------------------------------------------------------


@needs_cuda
@pytest.mark.parametrize("camera_model", ["pinhole", "ucm"])
def test_the_predicted_camera_fed_back_reproduces_the_pass_bitwise(camera_model, pytorch_attention):
    """The sharpest probe that the substitution sits where the prediction is consumed.

    An intervention that landed anywhere else, a rounding on the way in or a camera applied twice,
    would still produce a plausible image and a plausible table; what it could not do is reproduce
    the un-overridden pass bit for bit. So this is `torch.equal` on every tensor the result carries,
    the Gaussians included, and not a tolerance on the render.
    """
    device = torch.device("cuda")
    model = build(camera_model, device)
    data = batch(device)
    with torch.no_grad():
        plain = tensors(model(data))
        fed_back = tensors(model(data, fxfycxcy_override=plain["fxfycxcy"]))
    assert equal_everywhere(plain, fed_back) == []


@needs_cuda
@pytest.mark.parametrize("camera_model", ["pinhole", "ucm"])
def test_a_camera_that_moved_builds_a_different_scene(camera_model, pytorch_attention):
    """The negative control of the test above, and the whole point of the argument.

    A longer focal length has to reach the Gaussian centres themselves and not only the render,
    because that is the difference between a scene rebuilt with a camera and a scene rendered with
    it. `pixelalign_xyz` is where that shows: the centres sit on the rays of the input views.
    """
    device = torch.device("cuda")
    model = build(camera_model, device)
    data = batch(device)
    with torch.no_grad():
        plain = tensors(model(data))
        moved = plain["fxfycxcy"].clone()
        moved[:, :2] *= 1.1
        rebuilt = tensors(model(data, fxfycxcy_override=moved))
    differing = set(equal_everywhere(plain, rebuilt))
    assert "render" in differing, "the image has to follow the camera"
    assert "pixelalign_xyz" in differing, "and so do the Gaussian centres, this is a rebuild"
    assert "gaussians.0.xyz" in differing
    assert "gaussians.0.opacity" in differing, "the scene is predicted again, not transformed"
    assert torch.equal(rebuilt["fxfycxcy"], moved), "the result reports the camera it was given"


@needs_cuda
@pytest.mark.parametrize("camera_model", ["pinhole", "ucm"])
def test_the_override_moves_the_intrinsics_and_leaves_the_poses_alone(camera_model, pytorch_attention):
    """Only the camera, never the pose: the refinement fits a focal length and nothing else."""
    device = torch.device("cuda")
    model = build(camera_model, device)
    data = batch(device)
    with torch.no_grad():
        plain = tensors(model(data))
        moved = plain["fxfycxcy"].clone()
        moved[:, :2] *= 1.1
        rebuilt = tensors(model(data, fxfycxcy_override=moved))
    for key in ("c2w", "c2w_input", "c2w_target"):
        assert torch.equal(plain[key], rebuilt[key]), key
    # The same views on both passes as well, or the two renders would not be of the same thing.
    for key in ("input_idx", "target_idx", "target_image"):
        assert torch.equal(plain[key], rebuilt[key]), key
