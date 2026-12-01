"""More than one Gaussian per input pixel: `model.gs_per_pixel_sqrt`.

The transformer stays at the configured image size and keeps its 16 by 16 pixel tokens. Only the
last linear layer grows: with `u = model.gs_per_pixel_sqrt` every token decodes a (16u) by (16u)
block, so the Gaussian grid, the rays the Gaussians sit on, the rendering and the loss all live at
`u` times the image size, and the loader hands over a real image of that size instead of an
interpolated one.

What these tests are here to pin:

* `u = 1` is the model as it was. The bit identity against the previous revision of the code itself
  was checked once, outside pytest, by capturing the full state dict and every tensor of a forward
  pass of the tiny model before the change and comparing them after with `torch.equal`; all of them
  were equal. What stays here is the structural half of that claim, which does not need a git
  checkout to run: the head keeps its width, the scale bounds keep their values, the Gaussian grid
  and the render resolution stay the image resolution.
* The initialisation that carries a trained checkpoint across: every pixel row of the old head goes
  to its `u*u` children and nowhere else, and the model that comes out of it renders what the model
  it came from rendered.
* The pieces that would quietly produce a wrong number rather than an error: a `scaling_max` that
  does not move with the bias would keep exactly the largest Gaussians large, and the target
  interpolation in `train.compute_loss` would score a high resolution rendering against a blown up
  low resolution image.

Run from the repository root:
    pytest tests/test_hires_head.py
"""

import io
import math
import os
import random as pyrandom
import shutil
import sys
import tempfile

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from easydict import EasyDict as edict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

cv2 = pytest.importorskip("cv2")

import train
import test_camera_aug as aug_tests
import test_eucm_base as eucm_tests

needs_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="the renderer needs a GPU")

# The tiny model of test_eucm_base: 16 by 16 images, 8 by 8 patches, so 2 by 2 tokens.
IMAGE = 16
PATCH = 8
CHANNELS = 3 + (3 + 1) ** 2 * 3 + 3 + 4 + 1  # xyz, sh, scaling, rotation, opacity


def config(u, views=3, inputs=2, **model):
    """The tiny model of test_eucm_base with a view split this file can choose.

    The default is the split that file uses, two input views and one target view. The video renderer
    interpolates a trajectory through the target views and needs at least two of them, so the tests
    that ask for `create_visual` take four views instead.
    """
    cfg = eucm_tests.model_config("eucm", gs_per_pixel_sqrt=u, **model)
    cfg.training.num_views = views
    cfg.training.num_input_views = inputs
    cfg.training.num_target_views = views - inputs
    return cfg


def build(u, monkeypatch, views=3, inputs=2, **model):
    return eucm_tests.build_model(config(u, views, inputs, **model), monkeypatch)


def batch(u, views=3, device="cuda", seed=0):
    """The tiny batch, plus the high resolution views the model needs once u is above one.

    The low resolution images are the same tensors for every u, so two models disagreeing about the
    rendering cannot be blamed on different inputs to the transformer.
    """
    g = torch.Generator().manual_seed(seed)
    data = {"image": torch.rand(1, views, 3, IMAGE, IMAGE, generator=g).to(device)}
    if u > 1:
        g = torch.Generator().manual_seed(seed + 100)
        data["image_hr"] = torch.rand(1, views, 3, IMAGE * u, IMAGE * u, generator=g).to(device)
    return data


def psnr(a, b):
    return -10.0 * math.log10(max(F.mse_loss(a, b).item(), 1e-12))


# ---------------------------------------------------------------------------------------------------
# 1. u = 1 is the model from before


@needs_gpu
def test_one_gaussian_per_pixel_keeps_the_head_and_the_resolutions(monkeypatch):
    """Every quantity the switch touches is at the value it had before the switch existed."""
    model = build(1, monkeypatch)

    assert (model.gph, model.gpw) == (model.ph, model.pw) == (PATCH, PATCH)
    assert model.image_token_decoder[1].out_features == PATCH * PATCH * CHANNELS
    assert (model.gaussian_image.height, model.gaussian_image.width) == (IMAGE, IMAGE)
    assert model.upsampler.scaling_bias == config(1).model.get("scaling_bias", -2.3)
    assert model.upsampler.scaling_max == config(1).model.get("scaling_max", -1.2)
    assert model.corner_mask.numel() == IMAGE * IMAGE

    result = model(batch(1))
    assert result.render.shape[-2:] == (IMAGE, IMAGE)
    assert result.target_image.shape[-2:] == (IMAGE, IMAGE)


@needs_gpu
def test_the_switch_defaults_to_one(monkeypatch):
    """A config without the key behaves like a config with the key at 1, parameter set included."""
    base = config(1)
    del base.model["gs_per_pixel_sqrt"]
    without = eucm_tests.build_model(base, monkeypatch)
    with_one = build(1, monkeypatch)

    assert without.gs_per_pixel_sqrt == 1
    shapes = {name: tuple(p.shape) for name, p in without.named_parameters()}
    assert shapes == {name: tuple(p.shape) for name, p in with_one.named_parameters()}


@needs_gpu
def test_a_nonsense_factor_is_refused(monkeypatch):
    with pytest.raises(ValueError):
        build(0, monkeypatch)


# ---------------------------------------------------------------------------------------------------
# 2. the head really is u*u times wider and everything downstream follows


@needs_gpu
@pytest.mark.parametrize("u", [2, 3])
def test_the_head_and_the_gaussian_grid_grow_with_u(u, monkeypatch):
    model = build(u, monkeypatch, views=4)

    assert (model.gph, model.gpw) == (PATCH * u, PATCH * u)
    assert model.image_token_decoder[1].out_features == (PATCH * u) ** 2 * CHANNELS
    assert (model.gaussian_image.height, model.gaussian_image.width) == (IMAGE * u, IMAGE * u)
    assert model.corner_mask.numel() == (IMAGE * u) ** 2

    result = model(batch(u, views=4), create_visual=True)
    # One Gaussian per sub pixel of every input view, rendered and supervised at the fine resolution.
    assert result.render.shape[-2:] == (IMAGE * u, IMAGE * u)
    assert result.target_image.shape[-2:] == (IMAGE * u, IMAGE * u)
    assert result.pixelalign_xyz.shape[-2:] == (IMAGE * u, IMAGE * u)
    assert result.gaussians[0].get_xyz.shape[0] == 2 * (IMAGE * u) ** 2  # two input views


@needs_gpu
def test_the_high_resolution_target_is_required_and_checked(monkeypatch):
    """Silence here would mean training against whatever happened to be in the batch."""
    model = build(2, monkeypatch)
    with pytest.raises(ValueError, match="image_hr"):
        model(eucm_tests.sample_batch())

    wrong = batch(2)
    wrong["image_hr"] = wrong["image_hr"][..., :-2, :-2]
    with pytest.raises(ValueError, match="expected"):
        model(wrong)


@needs_gpu
def test_the_data_mask_has_to_come_in_the_high_resolution_too(monkeypatch):
    """The mask hides the Gaussians of the empty image border, so it indexes the Gaussian grid."""
    model = build(2, monkeypatch, mask_input_corners=True)
    data = batch(2)
    data["data_mask"] = torch.ones(1, 3, 1, IMAGE, IMAGE, device="cuda")
    with pytest.raises(ValueError, match="data_mask_hr"):
        model(data)

    data["data_mask_hr"] = torch.ones(1, 3, 1, IMAGE * 2, IMAGE * 2, device="cuda")
    data["data_mask_hr"][..., :4, :] = 0.0
    result = model(data)
    assert result.target_data_mask.shape[-2:] == (IMAGE * 2, IMAGE * 2)
    assert result.render.shape[-2:] == (IMAGE * 2, IMAGE * 2)


# ---------------------------------------------------------------------------------------------------
# 3. the scale bounds


@pytest.mark.parametrize("u", [1, 2, 4])
def test_both_scale_bounds_move_with_u(u):
    """Lowering only the bias would leave exactly the Gaussians that sit at the cap at their old size.

    The cap is not decoration: config/erayzer_train_tartanair.yaml has scaling_bias -3.0 and
    scaling_max -2.0, one log unit apart, so a trained checkpoint keeps its largest Gaussians right
    at it. A cap that stays put would hold those at their old footprint while every other Gaussian
    shrinks by log(u), which is the opposite of what a finer head is for.
    """
    from erayzer_core.model.erayzer import GaussiansUpsampler

    cfg = config(u)
    cfg.model.scaling_bias = -3.0
    cfg.model.scaling_max = -2.0
    upsampler = GaussiansUpsampler(cfg)

    assert upsampler.scaling_bias == pytest.approx(-3.0 - math.log(u))
    assert upsampler.scaling_max == pytest.approx(-2.0 - math.log(u))
    assert upsampler.opacity_bias == cfg.model.get("opacity_bias", -2.0), "opacity is untouched"


SCALING_CHANNELS = slice(3 + (3 + 1) ** 2 * 3, 3 + (3 + 1) ** 2 * 3 + 3)
"""Where the three scaling channels sit in the head output, the split [3, 48, 3, 4, 1] of to_gs.

Derived rather than written as 51:54 by hand: an index that silently lands on the rotation instead
makes the test below pass while measuring nothing, which is exactly what happened once.
"""


def to_gs_scaling(u, raw, monkeypatch):
    """The scaling `to_gs` predicts for this raw head output, with bias -3.0 and cap -2.0."""
    cfg = config(u)
    cfg.model.scaling_bias = -3.0
    cfg.model.scaling_max = -2.0
    model = eucm_tests.build_model(cfg, monkeypatch)
    return model.upsampler.to_gs(raw)[2]


# ---------------------------------------------------------------------------------------------------
# 3b. the children on the tangent plane instead of on a sphere
#
# The diagnosis on the real checkpoint found the error of the rebuild rising monotonically by a
# factor of 2.5 across the slant of the surface, while a control carrying the resolution change and
# no tiling stayed flat. These pin the correction that follows from it.


def depth_field(height, width, builder):
    """A [1, 1, 1, h, w] depth map from a function of the pixel indices, for the offset tests."""
    y, x = torch.meshgrid(
        torch.arange(height, dtype=torch.float32),
        torch.arange(width, dtype=torch.float32),
        indexing="ij",
    )
    return builder(y, x)[None, None, None]


def offset_of(depth, u=2, focal=100.0, **kwargs):
    from erayzer_core.model.erayzer import tangent_plane_depth_offset

    return tangent_plane_depth_offset(depth, u, torch.tensor([[focal]]), **kwargs)


def test_a_surface_facing_the_camera_needs_no_correction():
    """Where the depth does not change, a sphere and a plane are the same thing."""
    flat = depth_field(16, 16, lambda y, x: torch.full_like(y, 3.0))
    assert torch.equal(offset_of(flat), torch.zeros_like(flat))


def test_a_slanted_surface_gets_the_tangent_plane_term():
    """The first order term, checked against the plane it is supposed to reproduce.

    A depth that rises by `slope` per COARSE pixel puts child (i, j) of a block at the offset
    ((i + 0.5) / u - 0.5) coarse pixels from its parent, so its range has to move by that times the
    slope. With u = 2 the four children sit at -0.25 and +0.25, so the term is -+ slope / 4.
    """
    u, slope = 2, 0.02
    # rises by `slope` per coarse pixel, so by slope/u per fine pixel
    ramp = depth_field(16, 16, lambda y, x: 3.0 + slope * x / u)
    offset = offset_of(ramp, u=u)[0, 0, 0]

    inner = offset[4:-4, 4:-4]  # away from the replicate padded border
    left = inner[:, 0::2]       # the children at -0.25 of their block
    right = inner[:, 1::2]      # and at +0.25
    assert torch.allclose(left, torch.full_like(left, -slope / 4), atol=1e-6)
    assert torch.allclose(right, torch.full_like(right, slope / 4), atol=1e-6)
    # a pure x slope moves nothing in y, so the two rows of a block agree
    assert torch.allclose(inner[0::2, :], inner[1::2, :], atol=1e-7)


def test_a_depth_edge_leaves_the_children_where_they_were():
    """At a silhouette the gradient is a jump between two surfaces, not the tilt of one.

    A plane fitted there would throw children far in front of or behind both surfaces. The
    diagnosis found 36 percent of all pixels on such edges, carrying the highest error of any
    group, so this is a third of the image and not a corner case.
    """
    step = depth_field(16, 16, lambda y, x: torch.where(x < 8, 2.0, 6.0))
    offset = offset_of(step)[0, 0, 0]

    # the blocks that straddle the jump, in coarse coordinates 3 and 4, are left alone
    assert torch.equal(offset[:, 6:10], torch.zeros_like(offset[:, 6:10]))
    # and so is everything else here, because a flat surface needs nothing either
    assert torch.equal(offset, torch.zeros_like(offset))


def test_the_edge_guard_is_what_keeps_a_jump_from_moving_anything():
    """The negative control for the test above: without the guard, the jump would move children."""
    step = depth_field(16, 16, lambda y, x: torch.where(x < 8, 2.0, 6.0))
    # a threshold high enough to call the jump a slope is the mutation, done from the outside
    unguarded = offset_of(step, max_relative_step=10.0, max_offset=1e6)[0, 0, 0]
    assert unguarded.abs().max().item() > 0.1, "the jump really would move children a long way"


def test_no_child_moves_further_than_its_own_footprint():
    """A child moved further than a couple of its own spacings is a Gaussian somewhere else."""
    u, focal = 2, 100.0
    steep = depth_field(16, 16, lambda y, x: 3.0 + 0.8 * x / u)
    # a slope steep enough that the cap has to bite, with the edge guard switched off so that the
    # cap is what is being measured and not the guard
    offset = offset_of(steep, u=u, focal=focal, max_relative_step=10.0, max_offset=2.0)[0, 0, 0]

    spacing = 3.0 / focal  # one fine pixel of lateral spacing at the near end of the ramp
    assert offset.abs().max().item() <= 2.0 * (steep.max().item() / focal) + 1e-6
    assert offset.abs().max().item() > spacing, "a cap that binds everywhere would be no correction"

    # and a cap of zero is the same as the correction being off
    capped = offset_of(steep, u=u, focal=focal, max_relative_step=10.0, max_offset=0.0)
    assert torch.equal(capped, torch.zeros_like(capped))


def test_one_gaussian_per_pixel_has_nothing_to_put_on_a_plane():
    flat = depth_field(16, 16, lambda y, x: 3.0 + 0.02 * x)
    assert torch.equal(offset_of(flat, u=1), torch.zeros_like(flat))


def test_the_correction_reads_the_block_mean_and_not_the_fine_map():
    """The gradient belongs on the coarse grid, which is the grid the surface is sampled on.

    At step 0 the fine depth map is piecewise constant inside a block, so differentiating it would
    see every block boundary as a cliff and nothing in between. The test gives a map that is
    constant per block and rises between blocks, which is exactly that case.
    """
    u, slope = 2, 0.02
    blocky = depth_field(16, 16, lambda y, x: 3.0 + slope * torch.div(x, u, rounding_mode="floor"))
    offset = offset_of(blocky, u=u)[0, 0, 0]
    inner = offset[4:-4, 4:-4]
    assert torch.allclose(inner[:, 0::2], torch.full_like(inner[:, 0::2], -slope / 4), atol=1e-6)
    assert torch.allclose(inner[:, 1::2], torch.full_like(inner[:, 1::2], slope / 4), atol=1e-6)


@needs_gpu
def test_the_tangent_switch_is_off_by_default_and_does_something_when_on(monkeypatch):
    """Off has to be today's model to the bit; on has to move the picture, or it is decoration."""
    plain = build(2, monkeypatch)
    assert plain.tile_tangent_depth is False

    corrected = build(2, monkeypatch, tile_tangent_depth=True)
    corrected.load_state_dict(plain.state_dict(), strict=True)
    assert corrected.tile_tangent_depth is True

    data = batch(2)
    with torch.no_grad():
        before, after = plain(data).render, corrected(data).render
    assert not torch.equal(before, after), "the switch has to reach the Gaussians"
    # it is a sub pixel correction, not a different scene
    assert psnr(after, before) > 20.0

    # and the same model with the correction on but at u = 1 is untouched
    one = build(1, monkeypatch, tile_tangent_depth=True)
    one_plain = build(1, monkeypatch)
    one.load_state_dict(one_plain.state_dict(), strict=True)
    with torch.no_grad():
        assert torch.equal(one(batch(1)).render, one_plain(batch(1)).render)


@needs_gpu
def test_the_sweep_warns_that_it_cannot_judge_the_tangent_correction(monkeypatch, capsys):
    """Its target is the parent's rendering, and the parent sits on the sphere by construction.

    A correction whose purpose is to leave that sphere scores worse against it while being more
    correct, so the obvious reading of the column is the wrong one and the script has to say so.
    """
    sweep = load_script("tile_shift_sweep.py")
    monkeypatch.setattr(
        sys,
        "argv",
        ["tile_shift_sweep.py", "--size", "48", "--factor", "2",
         "--scale-shifts=-0.6931", "--opacity-shifts=0.0", "--tangent"],
    )
    sweep.main()
    printed = capsys.readouterr().out
    assert "WARNING" in printed and "cannot be judged" in printed
    assert "step 0 evaluation against the real frames" in printed


def test_the_antialias_split_keeps_its_control_free_of_the_finer_head():
    """B has to be the COARSE model's own Gaussians, or the split measures nothing.

    The whole point of B is that it carries the resolution change and no tiling: same scene, same
    Gaussians, same camera, only the sampling differs. If it were built from the fine model's
    Gaussians, B - A and C - B would both be about the head and the split would be a fiction.
    """
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    source = open(os.path.join(repo, "scripts", "hires_antialias_split.py")).read()
    control = source[source.index("drawn = coarse_model.renderer(") : source.index("antialiased =")]
    assert "coarse.gaussians[0]" in control
    assert "fine." not in control, "the control must not touch the fine model"
    assert "coarse_model.renderer" in control
    # and all three are scored by the evaluation's own functions, on one mask
    assert source.count("evaluate.score_views") == 1 and source.count("evaluate.score_ssim") == 1
    assert source.count("loss_render_mask(") == 1


# ---------------------------------------------------------------------------------------------------
# 9. the input views scored apart from the target views
#
# The one measurement that separates the two reasons a reconstruction can be blurry. The Gaussians
# are pixel aligned to the input views, so a blurry input view means the representation cannot hold
# the detail; a sharp input view next to a blurry target view means the geometry does not carry it.


@needs_gpu
def test_rendering_the_input_views_is_off_by_default(monkeypatch):
    """A second render of the whole scene, so nothing in training may pay for it."""
    model = build(1, monkeypatch, views=4)
    assert model.render_input_views is False
    result = model(batch(1, views=4))
    for key in ("render_input", "input_image", "input_data_mask", "fxfycxcy_input_px"):
        assert result.get(key) is None, key


@needs_gpu
@pytest.mark.parametrize("u", [1, 2])
def test_the_input_render_uses_the_input_cameras_and_the_input_frames(u, monkeypatch):
    """The correctness that decides whether the number means anything at all.

    Scoring the input IMAGES against a rendering taken from the TARGET cameras would still produce
    a plausible looking psnr, and it would be a measurement of nothing. So the rendering is checked
    against an independent one built from the frozen scene with the input poses, and the target it
    is scored against is checked to be the input frames and not the target frames.
    """
    # Ten views, the count the real config uses, so ERayZer does not pad the batch up to ten by
    # repeating the last view. With padding the view indices address the PADDED tensors and a
    # gather against the raw batch would run off the end.
    model = build(u, monkeypatch, views=10, inputs=5, render_input_views=True)
    model.config.evaluation = {"checkpoint_path": "", "out_dir": ""}  # so gaussians[0] exists
    data = batch(u, views=10)
    with torch.no_grad():
        result = model(data)

    size = IMAGE * u
    assert result.render_input.shape[-2:] == (size, size)
    assert result.render_input.shape[1] == result.input_idx.shape[1], "one render per input view"

    # the target of the input score is the INPUT frames, gathered the same way the model gathers
    rows = torch.arange(1, device="cuda")[:, None]
    expected = data["image_hr" if u > 1 else "image"][rows, result.input_idx]
    assert torch.equal(result.input_image, expected)
    if u > 1:
        assert torch.equal(result.input_image_lowres, data["image"][rows, result.input_idx])
        assert result.input_image_lowres.shape[-2:] == (IMAGE, IMAGE)

    # and it really is a different rendering from the target one
    assert not torch.equal(result.render_input, result.render)

    # rebuilt independently from the frozen scene with the INPUT poses: same picture
    gaussians = result.gaussians[0]
    with torch.no_grad():
        again = model.renderer(
            gaussians.get_xyz[None],
            gaussians.get_features[None],
            gaussians._scaling[None],
            gaussians._rotation[None],
            gaussians._opacity[None],
            size,
            size,
            C2W=result.c2w_input,
            fxfycxcy=result.fxfycxcy_input_px,
        ).render
    assert torch.allclose(again, result.render_input, atol=1e-5)

    # the negative control: the target poses give a different picture, so the check above bites
    with torch.no_grad():
        wrong = model.renderer(
            gaussians.get_xyz[None],
            gaussians.get_features[None],
            gaussians._scaling[None],
            gaussians._rotation[None],
            gaussians._opacity[None],
            size,
            size,
            C2W=result.c2w_target,
            fxfycxcy=result.fxfycxcy_target,
        ).render
    assert not torch.allclose(wrong, result.render_input, atol=1e-3)


@needs_gpu
def test_the_input_intrinsics_are_in_pixels_not_fractions(monkeypatch):
    """fxfycxcy_input is normalised; rendering with it unscaled would give a focal length of 0.3 px."""
    model = build(2, monkeypatch, views=10, inputs=5, render_input_views=True)
    result = model(batch(2, views=10))
    size = IMAGE * 2
    assert torch.allclose(
        result.fxfycxcy_input_px[..., :4],
        result.fxfycxcy_input[..., :4] * size,
        atol=1e-4,
    )
    # alpha, and beta where it exists, are shape parameters and stay unscaled
    assert torch.equal(result.fxfycxcy_input_px[..., 4:], result.fxfycxcy_input[..., 4:])
    assert result.fxfycxcy_input_px[..., 0].mean().item() > 1.0, "a focal length in pixels"


@needs_gpu
def test_rendering_the_input_views_leaves_the_target_score_alone(monkeypatch):
    """The diagnosis must not move the number it is diagnosing."""
    plain = build(2, monkeypatch, views=4)
    extra = build(2, monkeypatch, views=4, render_input_views=True)
    extra.load_state_dict(plain.state_dict(), strict=True)

    data = batch(2, views=4)
    with torch.no_grad():
        a, b = plain(data), extra(data)
    assert torch.equal(a.render, b.render)
    assert torch.equal(a.target_image, b.target_image)
    assert torch.equal(a.target_idx, b.target_idx)


@needs_gpu
def test_the_input_scores_reach_metrics_and_the_csv(tiny_root, monkeypatch):
    """End to end, because the columns are the deliverable and not the tensors."""
    cfg = config(2, views=3, inputs=2)
    cfg.model.image_tokenizer.image_size = 32
    cfg.model.image_tokenizer.patch_size = 16
    cfg.model.target_image = {"height": 32, "width": 32}
    cfg.model.render_input_views = True

    with tempfile.TemporaryDirectory() as tmp:
        metrics, summary = run_evaluation(tmp, cfg, tiny_root, monkeypatch)

    values = {
        line.split(": ")[0]: line.split(": ")[1]
        for line in metrics.splitlines()
        if ": " in line and not line.startswith("#")
    }
    for key in ("psnr_input", "ssim_input", "psnr_input_lowres", "ssim_input_lowres"):
        assert key in values, key
        assert math.isfinite(float(values[key]))
    # the gap is the diagnosis, so it is computed and not left to the reader
    assert float(values["psnr_novel_view_cost"]) == pytest.approx(
        float(values["psnr_input"]) - float(values["psnr"]), abs=1e-3
    )
    assert "psnr_input scores the INPUT views" in metrics, "the note travels with the number"

    header = summary.splitlines()[0].split(",")
    assert header[-3:] == ["RPA@5", "RPA@15", "RPA@30"], "the pose columns stay last"
    assert "psnr_input" in header and "ssim_input_lowres" in header
    body = summary.splitlines()[1].split(",")
    assert len(body) == len(header)


@needs_gpu
def test_a_run_without_the_switch_keeps_the_old_columns(tiny_root, monkeypatch):
    """The negative control for the test above: no switch, no columns, no note."""
    cfg = config(1, views=3, inputs=2)
    cfg.model.image_tokenizer.image_size = 32
    cfg.model.image_tokenizer.patch_size = 16
    cfg.model.target_image = {"height": 32, "width": 32}

    with tempfile.TemporaryDirectory() as tmp:
        metrics, summary = run_evaluation(tmp, cfg, tiny_root, monkeypatch)
    assert "psnr_input" not in metrics and "psnr_novel_view_cost" not in metrics
    assert summary.splitlines()[0].split(",") == [
        "basename", "mse", "psnr", "ssim", "RPA@5", "RPA@15", "RPA@30"
    ]


# ---------------------------------------------------------------------------------------------------
# 10. the two oracles: build the scene with the true camera, or the true poses


def test_the_similarity_alignment_recovers_an_exact_similarity():
    """The arithmetic, against a similarity put in by hand, including the scale."""
    from erayzer_core.utils.camera_eval import align_similarity

    g = torch.Generator().manual_seed(0)
    n = 7
    source = torch.eye(4).repeat(n, 1, 1)
    source[:, :3, 3] = torch.randn(n, 3, generator=g)
    source[:, :3, :3] = torch.linalg.qr(torch.randn(n, 3, 3, generator=g))[0]
    rotation = torch.linalg.qr(torch.randn(3, 3, generator=g))[0]
    rotation = rotation * torch.det(rotation).sign()
    factor, shift = 3.7, torch.tensor([1.0, -2.0, 0.5])

    target = source.clone()
    target[:, :3, :3] = rotation @ source[:, :3, :3]
    target[:, :3, 3] = factor * (source[:, :3, 3] @ rotation.T) + shift

    aligned, scale = align_similarity(source, target)
    assert scale.item() == pytest.approx(factor, rel=1e-4)
    assert (aligned - target).abs().max().item() < 1e-5


def test_the_alignment_refuses_to_invent_a_scale_it_cannot_know():
    """One camera, or all of them in one spot, carries no scale information at all."""
    from erayzer_core.utils.camera_eval import align_similarity

    still = torch.eye(4).repeat(4, 1, 1)  # four cameras, all at the origin
    target = torch.eye(4).repeat(4, 1, 1)
    target[:, :3, 3] = torch.tensor([5.0, 0.0, 0.0])
    _, scale = align_similarity(still, target)
    assert scale.item() == pytest.approx(1.0), "no spread, no scale, and no guess either"

    single = torch.eye(4)[None]
    _, scale = align_similarity(single, single.clone())
    assert scale.item() == pytest.approx(1.0)


def test_the_alignment_never_returns_a_mirror():
    """A reflection fits the centres just as well and is not a rotation; the determinant decides."""
    from erayzer_core.utils.camera_eval import align_similarity

    g = torch.Generator().manual_seed(3)
    n = 6
    source = torch.eye(4).repeat(n, 1, 1)
    source[:, :3, 3] = torch.randn(n, 3, generator=g)
    target = source.clone()
    target[:, :3, 3] = source[:, :3, 3] * torch.tensor([1.0, 1.0, -1.0])  # mirrored

    aligned, _ = align_similarity(source, target)
    recovered = aligned[:, :3, :3] @ source[:, :3, :3].transpose(1, 2)
    assert torch.allclose(torch.det(recovered), torch.ones(n), atol=1e-4)


@needs_gpu
def test_both_overrides_are_off_by_default_and_change_the_scene_when_on(monkeypatch):
    """With neither passed the forward pass is the one that existed before they did."""
    model = build(1, monkeypatch, views=10, inputs=5)
    data = batch(1, views=10)
    with torch.no_grad():
        plain = model(data)
        again = model(data, fxfycxcy_override=None, c2w_override=None)
    assert torch.equal(plain.render, again.render)

    with torch.no_grad():
        moved = model(data, fxfycxcy_override=plain.fxfycxcy.reshape(1, 10, -1) * 1.3)
    assert not torch.equal(moved.render, plain.render), "the camera override has to reach the scene"

    shifted = plain.c2w.clone()
    shifted[:, :, :3, 3] += 0.2
    with torch.no_grad():
        posed = model(data, c2w_override=shifted)
    assert not torch.equal(posed.render, plain.render), "the pose override has to reach the scene"


@needs_gpu
def test_an_override_of_the_wrong_shape_is_refused(monkeypatch):
    """It replaces the prediction entirely, so a broadcast row would be a silent different camera."""
    from erayzer_core.model.erayzer import replace_poses

    model = build(1, monkeypatch, views=10, inputs=5)
    data = batch(1, views=10)
    with torch.no_grad():
        plain = model(data)

    with pytest.raises(ValueError, match="same shape"):
        model(data, c2w_override=plain.c2w[:, :3])
    with pytest.raises(ValueError, match="same shape"):
        model(data, fxfycxcy_override=plain.fxfycxcy.reshape(1, 10, -1)[..., :3])
    with pytest.raises(TypeError):
        replace_poses([[0.0]], plain.c2w, 1, 10)


@needs_gpu
def test_unaligned_true_poses_visibly_collapse_the_reconstruction(monkeypatch):
    """The scale is the trap, and this is the proof that the alignment is what springs it.

    Poses are determined only up to a similarity, so ground truth poses dropped in as they come are
    in a unit the model's depths know nothing about. The reconstruction then falls apart while
    still producing a number. If this test ever stopped failing for the unaligned case, the
    alignment would have stopped doing anything and the oracle would be measuring something other
    than what it claims.
    """
    from erayzer_core.utils.camera_eval import align_similarity

    model = build(1, monkeypatch, views=10, inputs=5)
    data = batch(1, views=10)
    with torch.no_grad():
        plain = model(data)

    # a "ground truth" in another frame and another unit, which is what batch["c2w"] is
    g = torch.Generator().manual_seed(11)
    rotation = torch.linalg.qr(torch.randn(3, 3, generator=g))[0]
    rotation = (rotation * torch.det(rotation).sign()).to("cuda")
    truth = plain.c2w.clone()
    truth[0, :, :3, :3] = rotation @ plain.c2w[0, :, :3, :3]
    truth[0, :, :3, 3] = 25.0 * (plain.c2w[0, :, :3, 3] @ rotation.T) + torch.tensor(
        [4.0, -3.0, 7.0], device="cuda"
    )

    with torch.no_grad():
        raw = model(data, c2w_override=truth)
    aligned, scale = align_similarity(truth[0].float(), plain.c2w[0].float())
    assert scale.item() == pytest.approx(1 / 25.0, rel=1e-3), "the alignment found the unit"
    with torch.no_grad():
        fixed = model(data, c2w_override=aligned[None].to(truth))

    # The geometry is where the collapse is unambiguous, and it is the primary assertion: the
    # cameras of the unaligned run really are twenty five times further out, which is the whole
    # point, while the aligned ones are back where the model put them. The rendered IMAGE of a
    # randomly initialised model is low contrast mush, so its psnr moves far less than the scene
    # does; on a trained model it would move much more, and that is exactly why the picture is the
    # weaker instrument here and the geometry is the stronger one.
    raw_extent = raw.ray_o[0, :, :, 0, 0].norm(dim=-1).mean()
    fixed_extent = fixed.ray_o[0, :, :, 0, 0].norm(dim=-1).mean()
    plain_extent = plain.ray_o[0, :, :, 0, 0].norm(dim=-1).mean()
    assert fixed_extent.item() == pytest.approx(plain_extent.item(), rel=1e-3), "aligned is home"
    assert raw_extent.item() > 10.0 * max(fixed_extent.item(), 1e-6), "unaligned is far away"

    # the aligned poses are the predicted ones again, so the picture comes back
    assert psnr(fixed.render, plain.render) > 40.0
    # and the unaligned ones do not come close to that
    assert psnr(fixed.render, plain.render) > psnr(raw.render, plain.render) + 8.0


@needs_gpu
def test_the_oracle_refuses_the_path_where_the_truth_is_not_the_truth(tiny_root, monkeypatch):
    """On the stored frames batch['fxfycxcy'] is the nominal fx = width / 2 of the pinhole
    convention, which for a 195 degree equidistant lcam_fish is not the camera. An oracle there
    would force a WRONG camera and print it as an upper bound, so it is refused rather than
    computed.
    """
    import evaluate

    cfg = config(1, views=3, inputs=2)
    cfg.model.image_tokenizer.image_size = 32
    cfg.model.image_tokenizer.patch_size = 16
    cfg.model.target_image = {"height": 32, "width": 32}

    with tempfile.TemporaryDirectory() as tmp:
        with pytest.raises(ValueError, match="camera_augmentation"):
            run_evaluation(
                tmp, cfg, tiny_root, monkeypatch, evaluation__oracle_camera="true"
            )


@needs_gpu
def test_the_predicted_camera_as_an_override_changes_nothing_at_all(monkeypatch):
    """The probe that separates a broken mechanism from a wrong truth, and it costs nothing.

    Feed the model back the camera it just predicted. If the override machinery is sound the result
    has to be the same run, bit for bit; anything else and a surprising oracle number is a bug in
    the mechanism rather than a finding about the model. This is the test that said the mechanism
    was fine when the camera oracle came out 1.27 dB WORSE than no oracle at all.
    """
    model = build(1, monkeypatch, views=10, inputs=5)
    data = batch(1, views=10)
    with torch.no_grad():
        torch.manual_seed(7)
        plain = model(data)
        torch.manual_seed(7)
        echoed = model(data, fxfycxcy_override=plain.fxfycxcy.reshape(1, 10, -1))

    assert torch.equal(plain.render, echoed.render)
    assert torch.equal(plain.fxfycxcy, echoed.fxfycxcy)
    assert torch.equal(plain.target_image, echoed.target_image)


def test_the_two_alpha_conventions_are_the_same_alpha():
    """The loader's UCM and the model's are one formula, or every oracle camera is a wrong one."""
    from training.camera_augmentation import ucm_rho_norm
    from erayzer_core.model.utils_gaussian import camera_rho

    theta = torch.linspace(0.05, 1.4, 32, dtype=torch.float64)
    for alpha in (0.0, 0.3, 0.45, 0.62, 0.8):
        loader = torch.tensor(
            [float(ucm_rho_norm(float(t), alpha)) for t in theta], dtype=torch.float64
        )
        model = camera_rho(
            theta, "eucm", torch.tensor(alpha, dtype=torch.float64), torch.tensor(1.0, dtype=torch.float64)
        )
        assert torch.allclose(loader, model, atol=1e-12), alpha


@pytest.mark.parametrize("fov", [150.0, 170.0, 195.0])
def test_a_fisheye_draw_gets_one_camera_and_not_two_halves(fov):
    """An equidistant draw has NO true alpha, and that is the trap this closes.

    `batch["fxfycxcy"]` reports the focal of the EQUIDISTANT camera while `aug_alpha_true` reports
    the alpha of the closest UCM by shape. Put in one row they describe a camera that exists
    nowhere, wrong by 0.6 percent of the focal length at 150 degrees and 2 percent at 195, and a
    chimera is worse for the model than either half alone. The focal is therefore recomputed from
    the fitted alpha so the row is one coherent camera: the best camera of the family the model can
    express, which is what an upper bound for this model means.
    """
    import evaluate
    from training.camera_augmentation import MODEL_CODES, true_alpha, camera_rays as aug_rays

    camera = type("C", (), {"model": "fisheye", "fov_deg": fov, "alpha": None})()
    alpha = true_alpha(camera)
    size = 256
    equidistant = aug_rays("fisheye", fov, size, None)[2] / size

    batch_fields = {
        "fxfycxcy": torch.tensor([[[equidistant, equidistant, 0.5, 0.5]]]),
        "aug_alpha_true": torch.tensor([alpha]),
        "aug_model": torch.tensor([MODEL_CODES["fisheye"]]),
        "aug_fov_true": torch.tensor([fov]),
    }
    predicted = torch.zeros(1, 1, 6)
    truth = evaluate.true_intrinsics(batch_fields, predicted)

    # the row now describes one camera: its own alpha puts its own field of view on the image edge
    half = math.radians(fov) / 2.0
    rho = math.sin(half) / (alpha + (1 - alpha) * math.cos(half))
    assert truth[0, 0, 0].item() == pytest.approx(0.5 / rho, rel=1e-5)
    assert truth[0, 0, 4].item() == pytest.approx(alpha)
    assert truth[0, 0, 5].item() == 1.0
    # and it really differs from the equidistant focal, so the fix is not a no-op
    assert abs(truth[0, 0, 0].item() - equidistant) / equidistant > 0.005


def test_a_pinhole_or_ucm_draw_is_left_exactly_as_the_loader_reported_it():
    """Those two ARE UCM cameras, so their focal and their alpha already describe one camera."""
    import evaluate
    from training.camera_augmentation import MODEL_CODES

    for name, alpha in (("pinhole", 0.0), ("ucm", 0.5)):
        batch_fields = {
            "fxfycxcy": torch.tensor([[[0.3258, 0.3258, 0.5, 0.5]]]),
            "aug_alpha_true": torch.tensor([alpha]),
            "aug_model": torch.tensor([MODEL_CODES[name]]),
            "aug_fov_true": torch.tensor([150.0]),
        }
        truth = evaluate.true_intrinsics(batch_fields, torch.zeros(1, 1, 6))
        assert truth[0, 0, 0].item() == pytest.approx(0.3258), name
        assert truth[0, 0, 4].item() == pytest.approx(alpha), name


# ---------------------------------------------------------------------------------------------------
# 10b. the evaluation sees the same data twice
#
# evaluate.py seeded nothing: not torch, not numpy, not Python's random, and its loader had neither
# a generator nor a worker_init_fn, while train.py had all of them. On the augmented path the camera
# draw comes from random.getrandbits(63), so every run saw different cameras and two runs compared
# on that path were comparing their draws as much as their subject.


def drawn_cameras(root, seed, samples=3, **kwargs):
    """What the augmented loader draws for the first few samples of an evaluation."""
    import evaluate

    cfg = edict(
        {
            "data_repeat": samples,
            "dataset": {
                "name": "tartanair",
                "eval_path": root,
                "camera_name": "lcam_fish",
                "camera_augmentation": True,
                "camera_aug_per_view_fraction": 0.0,
                **kwargs,
            },
            "model": {"image_tokenizer": {"image_size": 32, "patch_size": 16}, "gs_per_pixel_sqrt": 1},
            "training": {
                "batch_size_per_gpu": 1,
                "num_workers": 0,
                "num_views": 2,
                "num_input_views": 1,
                "view_selector": {"type": "uniform"},
            },
            "evaluation": {"seed": seed},
        }
    )
    evaluate.seed_everything(seed)
    loader = evaluate.build_dataloader(cfg, rank=0, world_size=1)
    out = []
    for index, batch in enumerate(loader):
        if index >= samples:
            break
        out.append(
            (
                round(float(batch["aug_fov_true"].flatten()[0]), 4),
                round(float(batch["aug_alpha_true"].flatten()[0]), 4),
                int(batch["aug_model"].flatten()[0]),
            )
        )
    return out


def test_the_same_seed_draws_the_same_cameras(tiny_root):
    """The property every comparison on this path rests on, and which did not hold."""
    first = drawn_cameras(tiny_root, 20261201)
    second = drawn_cameras(tiny_root, 20261201)
    assert first == second
    assert len({camera[0] for camera in first}) > 1, "a constant draw would make this vacuous"


def test_a_different_seed_draws_different_cameras(tiny_root):
    """The negative control: the seeding pins the draw, it does not flatten it."""
    assert drawn_cameras(tiny_root, 20261201) != drawn_cameras(tiny_root, 999)


def test_the_loader_pins_its_workers_too(tiny_root):
    """A worker is another process, so seeding this one does not reach the draw it makes."""
    import evaluate

    cfg = edict(
        {
            "dataset": {"name": "tartanair", "eval_path": tiny_root, "camera_name": "lcam_fish"},
            "model": {"image_tokenizer": {"image_size": 32, "patch_size": 16}, "gs_per_pixel_sqrt": 1},
            "training": {"batch_size_per_gpu": 1, "num_workers": 2, "num_views": 2,
                         "num_input_views": 1, "view_selector": {"type": "uniform"}},
            "evaluation": {},
        }
    )
    loader = evaluate.build_dataloader(cfg, rank=0, world_size=1)
    assert loader.worker_init_fn is evaluate.worker_init_fn
    assert loader.generator is not None, "the worker seed must not come from the global generator"
    # the generator is tied to the configured seed, not to whatever the global one is at the time
    other = evaluate.build_dataloader(cfg, rank=0, world_size=1)
    assert loader.generator.initial_seed() == other.generator.initial_seed()


def test_seeding_changes_nothing_on_the_stored_frames(tiny_root):
    """The other findings stand on the plain path, so the pin must not have moved it.

    That path has no draw at all: the eval loader picks its views by linspace and reads the camera
    off the file. Two different seeds therefore have to give the identical sample.
    """
    import evaluate

    def plain(seed):
        evaluate.seed_everything(seed)
        data = aug_tests.build_dataset(tiny_root, camera_augmentation=False)
        return data[0]

    first, second = plain(1), plain(999999)
    assert torch.equal(first["image"], second["image"])
    assert torch.equal(first["fxfycxcy"], second["fxfycxcy"])
    assert torch.equal(first["index"], second["index"])


@needs_gpu
def test_two_arms_of_a_comparison_report_the_same_fingerprint(tiny_root, monkeypatch):
    """The fingerprint is what turns "they saw the same data" from an assumption into a check."""
    cfg = config(1, views=3, inputs=2)
    cfg.model.image_tokenizer.image_size = 32
    cfg.model.image_tokenizer.patch_size = 16
    cfg.model.target_image = {"height": 32, "width": 32}

    def run(**overrides):
        with tempfile.TemporaryDirectory() as tmp:
            metrics, _ = run_evaluation(tmp, cfg, tiny_root, monkeypatch, **overrides)
        values = {
            line.split(": ")[0]: line.split(": ")[1]
            for line in metrics.splitlines()
            if ": " in line and not line.startswith("#")
        }
        return values, metrics

    base, _ = run(dataset__camera_augmentation="true")
    same, text = run(dataset__camera_augmentation="true")
    assert base["data_fingerprint"] == same["data_fingerprint"]
    assert base["psnr"] == same["psnr"], "same data, same model, same number"
    assert "drawn_fov_mean" in base and "may be subtracted only if" in text

    other, _ = run(dataset__camera_augmentation="true", evaluation__seed="4242")
    assert other["data_fingerprint"] != base["data_fingerprint"], "a different draw is visible"

    # and on the stored frames there is no draw, so no note about one
    plain, plain_text = run(dataset__camera_augmentation="false")
    assert "drawn_fov_mean" not in plain
    assert "may be subtracted only if" not in plain_text


def test_the_truth_is_padded_the_way_the_model_pads_its_views():
    """An override covers every view including the padded repeats, or the shapes will not match."""
    import evaluate

    values = torch.arange(2 * 3 * 4, dtype=torch.float32).reshape(2, 3, 4)
    padded = evaluate.pad_views_like_model(values, 10)
    assert padded.shape == (2, 10, 4)
    assert torch.equal(padded[:, :3], values)
    for view in range(3, 10):
        assert torch.equal(padded[:, view], values[:, -1]), "the last view is the one repeated"
    # already long enough, nothing happens
    assert torch.equal(evaluate.pad_views_like_model(values, 3), values)


def test_the_oracle_note_travels_with_the_number():
    """Its absolute level belongs to no table but its own, and the file has to say so."""
    import evaluate

    for phrase in ("belong to NO table", "camera augmentation", "second forward pass"):
        assert phrase in evaluate.ORACLE_NOTE, phrase
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    source = open(os.path.join(repo, "evaluate.py")).read()
    assert 'handle.write(f"# {ORACLE_NOTE}\\n")' in source
    assert "ORACLE RUN (camera=" in source, "and it is printed at the start, not only at the end"


# ---------------------------------------------------------------------------------------------------
# 11. how big the Gaussians are, in pixels, in the middle and at the rim


@pytest.mark.parametrize("focal", [40.0, 120.0])
def test_the_magnifications_match_the_pinhole_closed_form(focal):
    """The core of the pixel conversion, against the one camera whose answer is known by hand.

    For a pinhole, r = f tan(theta), so the radial magnification dr/dtheta is f / cos^2(theta) and
    the tangential one r / sin(theta) is f / cos(theta). They differ by a factor cos(theta), which
    is exactly the anisotropy a single "size in pixels" has to average over, and it is why a wide
    camera cannot be described by one number without saying so.
    """
    stats = load_script("hires_gaussian_stats.py")
    camera = torch.tensor([focal, focal, 64.0, 64.0])
    radius, m_r, m_t = stats.radial_magnifications(camera, "pinhole", 60.0, steps=20001)

    theta = torch.atan(radius / focal)
    expected_r = focal / torch.cos(theta) ** 2
    expected_t = focal / torch.cos(theta)
    inner = slice(5, -5)  # the numerical derivative has no neighbours at the ends
    assert torch.allclose(m_r[inner], expected_r[inner], rtol=2e-3)
    assert torch.allclose(m_t[inner], expected_t[inner], rtol=2e-3)
    # and they really do part company away from the centre, or the anisotropy column is pointless
    assert float(m_t[-10] / m_r[-10]) == pytest.approx(float(torch.cos(theta[-10])), rel=2e-3)
    assert float(m_t[-10] / m_r[-10]) < 0.9


def test_a_wide_camera_magnifies_differently_at_its_rim():
    """The question the rings exist for: on a 195 degree fisheye the rim is not the centre."""
    stats = load_script("hires_gaussian_stats.py")
    size = 256
    focal = 0.26 * size
    camera = torch.tensor([focal, focal, size / 2, size / 2, 0.62, 1.0])
    radius, m_r, m_t = stats.radial_magnifications(camera, "eucm", size / 2)

    centre, rim = m_r[5].item(), m_r[-5].item()
    assert abs(centre / rim - 1.0) > 0.2, "a camera this wide cannot resolve the rim like the centre"
    assert (m_t[-5] / m_r[-5]).item() != pytest.approx(1.0, abs=0.05), "and it is anisotropic there"


@needs_gpu
def test_a_finer_head_really_has_smaller_gaussians(tiny_root, monkeypatch, capsys):
    """The probe on whether the finer head does the thing it exists for.

    Measured in pixels of the token grid, the one unit in which the two are comparable: in each
    model's OWN render pixels a finer head would come out the same size, because its Gaussians are
    half as big and its pixels are half as big too, and the check would be vacuous.
    """
    stats = load_script("hires_gaussian_stats.py")

    def median_size(factor):
        cfg = config(factor, views=3, inputs=2)
        cfg.model.scaling_bias = -3.0
        cfg.model.scaling_max = -2.0
        cfg.evaluation = edict({"checkpoint_path": "", "out_dir": ""})
        model = eucm_tests.build_model(cfg, monkeypatch)
        data = batch(factor, views=3)
        with torch.no_grad():
            result = model(data)
        size, opacity, fraction, aniso, ratio = stats.gaussian_sizes(model, result, cfg, factor)
        assert size.numel() == 2 * (IMAGE * factor) ** 2, "one value per Gaussian of the input views"
        assert 0.0 <= float(fraction.min()) and float(fraction.max()) < 2.0
        return float(size.median())

    coarse, fine = median_size(1), median_size(2)
    with capsys.disabled():
        print(f"\n  median Gaussian size, token pixels: u=1 {coarse:.4f}, u=2 {fine:.4f}, "
              f"ratio {fine / coarse:.3f}")
    assert fine / coarse == pytest.approx(0.5, rel=0.05), "a u = 2 head has to halve them"


def test_both_panels_are_drawn_by_one_drawer():
    """Two scripts laying out the same kind of figure differently make two figures nobody can pair."""
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for name in ("hires_compare_images.py", "hires_input_target_panel.py"):
        source = open(os.path.join(repo, "scripts", name)).read()
        assert "from erayzer_core.utils.panel import" in source, name
        assert "def draw_panel(" not in source, f"{name} must not carry its own copy"
        assert "def upscale(" not in source, name


def test_the_input_target_panel_turns_the_input_rendering_on():
    """It cannot draw the tile it exists for unless the model renders the input views."""
    panel = load_script("hires_input_target_panel.py")
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    base = os.path.join(repo, "config", "erayzer_train_tartanair.yaml")
    args = edict(
        config=base, checkpoint="/nowhere/last.pt", data="/nowhere/data", seed=1, overrides=[]
    )
    config = panel.build_config(args)
    assert bool(config.model.render_input_views) is True
    assert config.data_repeat == 1, "an evaluation scores each scene once"
    assert int(config.evaluation["seed"]) == 1, "and its draw is pinned like every other run here"


def test_the_teil0_job_runs_both_tools_on_one_checkpoint():
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    script = open(os.path.join(repo, "slurm", "hires_teil0.sh")).read()
    assert "scripts/hires_gaussian_stats.py" in script
    assert "scripts/hires_input_target_panel.py" in script
    assert "scripts/hires_sharpen_probe.py" in script
    assert "--seed" in script, "both arms of any comparison have to see the same draw"


def job_command_lines(tmp_path, script_name, extra=(), **environment):
    """Run a job script for real against a stubbed container and return what it would have run.

    The container, the data and the checkpoint are all stubs, so nothing is launched and nothing is
    read; what is exercised is the part that broke, the construction of the command line. Running
    the script rather than reading it is the point: the fault was a shell expansion, and no amount
    of grepping the source would have shown it.
    """
    import subprocess

    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    root = tmp_path / "repo"
    (root / "slurm").mkdir(parents=True)
    shutil.copy(os.path.join(repo, "slurm", script_name), root / "slurm" / script_name)
    (root / "slurm" / "common.sh").write_text(
        "export PROJECT_DIR=/stub\nexport REPO_DIR=%s\nexport DATA_DIR=/stub/data\n"
        "export PRETRAINED_DIR=/stub/pre\nexport RUNS_DIR=%s\nexport IMAGE=/stub/img.sqsh\n"
        "in_container() { printf '%%s\\n' \"$*\"; }\n" % (root, tmp_path / "runs")
    )
    # Two run directories, because the comparison job needs an old run and a new one; the others
    # ignore the second and are unaffected by it being there.
    run_dir = tmp_path / "runs" / "a-run"
    other_dir = tmp_path / "runs" / "b-run"
    for folder in (run_dir, other_dir):
        folder.mkdir(parents=True)
        (folder / "last.pt").write_text("")
        (folder / "config.yaml").write_text("")
    data = tmp_path / "env" / "Data_hard"
    data.mkdir(parents=True)
    (data / "image_lcam_fish.zip").write_text("")

    env = dict(os.environ)
    env.update(
        {
            "REPO_DIR": str(root),
            "RUN_NAME": "a-run",
            "RUN_DIR": str(run_dir),
            "OLD_RUN": "a-run",
            "NEW_RUN": "b-run",
            "OLD_DIR": str(run_dir),
            "NEW_DIR": str(other_dir),
            "ENV_NAME": str(data / "image_lcam_fish.zip"),
            "OUT_DIR": str(tmp_path / "out"),
            **{k: str(v) for k, v in environment.items()},
        }
    )
    done = subprocess.run(
        ["bash", str(root / "slurm" / script_name), *extra],
        capture_output=True, text=True, env=env, cwd=str(root),
    )
    # The return code is not the signal here: the stubbed container runs nothing, so the `cat` of
    # the report at the end of every one of these scripts has nothing to read and exits non zero.
    # What is being tested is the command line that would have been run, and a script that died
    # before building one produces no line at all, which the caller asserts on.
    lines = [
        line for line in done.stdout.splitlines()
        if "python scripts/" in line or "python evaluate.py" in line
    ]
    assert lines, f"no command was built; stderr was:\n{done.stderr[-2000:]}"
    return lines


@pytest.mark.parametrize("script_name", [
    "hires_teil0.sh", "hires_compare.sh", "hires_evaluate.sh",
    "hires_slant_diagnosis.sh", "hires_antialias_split.sh",
])
def test_a_job_script_called_with_no_extra_arguments_passes_no_empty_one(tmp_path, script_name):
    """The normal call, which is the one that was broken.

    `printf '%q ' "$@"` interpolated into a command line prints '' when there are no arguments,
    because bash applies the format once even with nothing to format. hires_teil0.sh did that and
    died after seven seconds on "unrecognized arguments:" with an empty argument. The other four
    expand a single array that always carries its own --config, so an empty expansion was never
    possible there; this test holds all five to the property rather than to the reason.
    """
    lines = job_command_lines(tmp_path, script_name)
    assert lines, "the script has to run something"
    for line in lines:
        assert "''" not in line, f"an empty argument in: {line}"
        assert '""' not in line, f"an empty argument in: {line}"
        assert not line.rstrip().endswith("python scripts/hires_gaussian_stats.py")


@pytest.mark.parametrize("script_name", ["hires_teil0.sh", "hires_evaluate.sh"])
def test_a_job_script_still_forwards_the_extra_arguments(tmp_path, script_name):
    """The fix must not throw away what the caller passed; both of these were used today."""
    extra = ["-s", "model.tile_scale_log_shift", "-0.25",
             "-s", "training.view_selector.max_frame_dist", "12"]
    lines = job_command_lines(tmp_path, script_name, extra=extra)
    for line in lines:
        assert "model.tile_scale_log_shift" in line and "-0.25" in line, line
        assert "training.view_selector.max_frame_dist" in line and "12" in line, line
        assert "''" not in line


def test_the_teil0_job_gives_every_tool_the_same_extra_arguments(tmp_path):
    """Several tools in one job, so an override has to reach all of them or they describe
    different runs and their outputs cannot be read side by side."""
    lines = job_command_lines(
        tmp_path, "hires_teil0.sh", extra=["-s", "model.camera_model", "eucm"]
    )
    expected = ["hires_gaussian_stats.py", "hires_input_target_panel.py", "hires_sharpen_probe.py"]
    assert len(lines) == len(expected), "every tool of the job"
    for line, tool in zip(lines, expected):
        assert tool in line, line
        assert "model.camera_model eucm" in line, line
        assert "''" not in line


def test_the_pixel_conversion_states_what_it_assumed():
    """A size "in pixels" is not readable without the assumptions behind it, so they are printed."""
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    source = open(os.path.join(repo, "scripts", "hires_gaussian_stats.py")).read()
    for phrase in ("isotropic equivalent", "small angle", "area equivalent magnification"):
        assert phrase in source, phrase
    # all three reach the OUTPUT, not just the docstring
    printed = source[source.index("approximations, all three of them") :]
    for phrase in ("isotropic equivalent", "small angle", "area equivalent"):
        assert phrase in printed, phrase
    assert "PIXELS OF THE {token_size} PIXEL TOKEN GRID" in source, "the unit has to be named"


# ---------------------------------------------------------------------------------------------------
# 12. does the loss itself reward softness


def circle_mask(size=64, radius=None):
    radius = radius if radius is not None else size / 2 - 6
    y, x = torch.meshgrid(
        torch.arange(size, dtype=torch.float32), torch.arange(size, dtype=torch.float32), indexing="ij"
    )
    inside = ((x + 0.5 - size / 2) ** 2 + (y + 0.5 - size / 2) ** 2) <= radius**2
    return inside.float()[None, None]


def test_the_sharpening_blur_reads_nothing_from_outside_the_mask():
    """The property both constraints rest on: a blur that reaches outside would ring the rim.

    The check is direct rather than visual: change the pixels OUTSIDE the valid region to anything
    at all and the blurred result inside must not move by a bit. A normalised convolution has that
    property and an ordinary one does not.
    """
    probe = load_script("hires_sharpen_probe.py")
    mask = circle_mask()
    g = torch.Generator().manual_seed(2)
    image = torch.rand(1, 3, 64, 64, generator=g)

    quiet = image * mask
    loud = quiet + (1 - mask) * 5.0  # wildly different outside, identical inside
    first, window = probe.masked_blur(quiet, mask, 1.0)
    second, _ = probe.masked_blur(loud, mask, 1.0)

    inside = mask.expand_as(first) > 0.5
    assert torch.allclose(first[inside], second[inside], atol=1e-5)
    # the negative control: an ordinary blur of the same images really does differ inside
    import torch.nn.functional as FF

    pad = window // 2
    naive_a = FF.avg_pool2d(FF.pad(quiet, (pad,) * 4, mode="reflect"), window, stride=1)
    naive_b = FF.avg_pool2d(FF.pad(loud, (pad,) * 4, mode="reflect"), window, stride=1)
    assert not torch.allclose(naive_a[inside], naive_b[inside], atol=1e-5)


def test_the_scoring_mask_drops_every_pixel_whose_window_touched_the_edge():
    """So no row of the table can hang on a seam, for the sharpened and the plain image alike."""
    probe = load_script("hires_sharpen_probe.py")
    mask = torch.zeros(1, 1, 32, 32)
    mask[..., 8:24, 8:24] = 1.0
    eroded = probe.erode(mask, 7)

    assert eroded.sum() < mask.sum(), "an erosion that drops nothing is not an erosion"
    # a 7 px window needs 3 px of margin on every side
    assert float(eroded[0, 0, 11, 11]) == 1.0
    assert float(eroded[0, 0, 8, 8]) == 0.0
    assert float(eroded[0, 0, 10, 10]) == 0.0
    assert float(eroded[0, 0, 0, 0]) == 0.0
    # and it never keeps a pixel the original mask did not have
    assert bool((eroded <= mask).all())


def test_the_probe_can_report_a_rise_and_not_only_a_fall():
    """A test whose answer is always the same answers nothing, so here is the opposite case.

    The target is a sharp image and the rendering is a blurred copy of it, which is exactly the
    situation where the softness IS the model's error. Sharpening has to gain there, and by a lot,
    or the probe could not tell the two explanations apart and its verdict would be worthless.
    """
    probe = load_script("hires_sharpen_probe.py")
    g = torch.Generator().manual_seed(5)
    size = 64
    mask = circle_mask(size)
    # something with real structure in it; noise has nothing a sharpener could restore
    base = torch.zeros(1, 3, size, size)
    base[..., ::6, :] = 1.0
    base[..., :, ::5] = 0.8
    base = base + 0.1 * torch.rand(1, 3, size, size, generator=g)
    target = base.clamp(0, 1)

    soft, window = probe.masked_blur(target, mask, 1.2)
    scoring = probe.erode(mask, window)
    plain = probe.score(soft.unsqueeze(1), target.unsqueeze(1), scoring.unsqueeze(1))
    sharpened, _ = probe.unsharp(soft, mask, 1.2, 1.0)
    better = probe.score(sharpened.unsqueeze(1), target.unsqueeze(1), scoring.unsqueeze(1))

    assert better["psnr"] > plain["psnr"] + 0.5, "sharpening a genuinely soft image has to gain"
    assert better["ssim"] > plain["ssim"]


def test_the_probe_scores_every_row_on_one_pixel_set():
    """The plain rendering is scored on the ERODED mask too, or the rows are not comparable."""
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    source = open(os.path.join(repo, "scripts", "hires_sharpen_probe.py")).read()
    body = source[source.index("scoring_mask = erode(") : source.index("if args.panel")]
    # A prefix, not the whole call: the argument list has grown once already and the property
    # being pinned is which MASK every row is scored on, not how many arguments score() takes.
    assert "score(pred, target, scoring" in body, "the unsharpened baseline uses the eroded mask"
    assert body.count("target, scoring") >= 2, "and so does every sharpened row"
    # flat_mask legitimately appears once more, as the denominator of kept_fraction: the eroded
    # mask is reported as a share of the full valid one. What matters is that no SCORE uses it.
    assert "target, flat_mask" not in body and "target, mask" not in body
    assert "kept_fraction" in body, "and how much the erosion cost is reported"


VGG_WEIGHTS = "/praktikum/notes/invest8/imagenet-vgg-verydeep-19.mat"
needs_vgg = pytest.mark.skipif(
    not os.path.exists(VGG_WEIGHTS), reason=f"no VGG19 weights at {VGG_WEIGHTS}"
)


@needs_vgg
@needs_gpu
def test_the_vgg_column_can_report_an_improvement_too():
    """The term carries most of this objective, so a column that can only say "worse" says nothing.

    Same shape of control as for psnr: a genuinely soft rendering of a sharp target, where the
    softness IS the error. The VGG loss has to FALL there, since lower is better for it, and that
    is what makes its verdict on the real renderings worth reading.
    """
    from erayzer_core.losses import PerceptualLoss

    probe = load_script("hires_sharpen_probe.py")
    vgg = PerceptualLoss(weight_path=VGG_WEIGHTS).cuda().eval()
    size = 96
    mask = circle_mask(size, radius=size / 2 - 8).cuda()
    g = torch.Generator().manual_seed(4)
    base = torch.zeros(1, 3, size, size)
    base[..., ::7, :] = 1.0
    base[..., :, ::6] = 0.7
    target = (base + 0.1 * torch.rand(1, 3, size, size, generator=g)).clamp(0, 1).cuda()

    soft, window = probe.masked_blur(target, mask, 1.2)
    scoring = probe.erode(mask, window).unsqueeze(1)
    weights = {"l2": 1.0, "perceptual": 0.2}

    plain = probe.score(soft.unsqueeze(1), target.unsqueeze(1), scoring, vgg, weights)
    sharpened, _ = probe.unsharp(soft, mask, 1.2, 1.0)
    better = probe.score(sharpened.unsqueeze(1), target.unsqueeze(1), scoring, vgg, weights)

    assert better["vgg"] < plain["vgg"], "lower is better, so sharpening a soft image must lower it"
    assert better["loss"] < plain["loss"], "and so must the objective built from it"
    assert better["psnr"] > plain["psnr"]


@needs_vgg
@needs_gpu
def test_the_vgg_term_is_masked_the_way_training_masks_it():
    """A feature space loss has no per pixel mask, so training composites the target in instead.

    `train.compute_loss` does `pred * mask + target * (1 - mask)` and hands THAT to the perceptual
    loss. Masking it any other way would produce a number the run was never optimising, which is
    the whole reason this probe exists.
    """
    from erayzer_core.losses import PerceptualLoss

    probe = load_script("hires_sharpen_probe.py")
    vgg = PerceptualLoss(weight_path=VGG_WEIGHTS).cuda().eval()
    g = torch.Generator().manual_seed(6)
    pred = torch.rand(1, 2, 3, 64, 64, generator=g).cuda()
    target = torch.rand(1, 2, 3, 64, 64, generator=g).cuda()
    mask = circle_mask(64).cuda().expand(1, 2, 1, 64, 64).contiguous()

    got = probe.score(pred, target, mask, vgg, {"l2": 1.0, "perceptual": 0.2})
    composited = pred * mask + target * (1 - mask)
    expected = float(vgg(composited.reshape(2, 3, 64, 64), target.reshape(2, 3, 64, 64)))
    assert got["vgg"] == pytest.approx(expected, rel=1e-5)

    # the negative control: handing it the raw prediction is a different number
    raw = float(vgg(pred.reshape(2, 3, 64, 64), target.reshape(2, 3, 64, 64)))
    assert abs(raw - expected) > 1e-4, "the mask has to matter, or this test proves nothing"

    # and the loss column really is the objective, built from the config's own weights
    assert got["loss"] == pytest.approx(1.0 * got["mse"] + 0.2 * got["vgg"], rel=1e-6)


def test_the_probe_reports_the_objective_the_run_was_trained_on():
    """Its config must not zero the perceptual weight: that term carries most of this loss."""
    probe = load_script("hires_sharpen_probe.py")
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    args = edict(
        config=os.path.join(repo, "config", "erayzer_train_tartanair.yaml"),
        checkpoint="/nowhere/last.pt", data="/nowhere/data", seed=1, overrides=[],
    )
    config = probe.build_config(args)
    assert float(config.training.perceptual_loss_weight) > 0.0, (
        "the probe would otherwise report a loss column that is only its own minority"
    )


def test_the_table_says_which_way_each_column_points():
    """Two of the four are qualities and two are losses, and a row of deltas cannot show that.

    This is the one mistake a table like this hides perfectly, so the direction is written in the
    header and each term additionally gets the word BETTER or worse next to its delta.
    """
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    source = open(os.path.join(repo, "scripts", "hires_sharpen_probe.py")).read()
    assert "higher is better: psnr, ssim.  LOWER is better: vgg, loss." in source
    assert '"BETTER" if improved else "worse"' in source.replace("'", '"')
    # the verdict is computed from a per measure direction, not from the sign of the delta alone
    assert '("vgg", False)' in source and '("psnr", True)' in source
    # and both outcomes for the VGG term are spelled out
    assert "pull against each other" in source
    assert "prefers the softer picture and not only its L2 part" in source


def test_a_missing_vgg_weight_file_is_loud():
    """A quietly dropped column would leave a table that looks complete and answers less."""
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    source = open(os.path.join(repo, "scripts", "hires_sharpen_probe.py")).read()
    assert "raise SystemExit(" in source
    guard = source[source.index("except FileNotFoundError") : source.index("if weights[")]
    assert "the VGG weights are missing" in guard
    assert "--no-perceptual" in guard, "and it says what the deliberate way out is"


def test_the_sharpen_probe_says_both_halves_of_the_answer():
    """The best number and the best looking amount can differ, and that would be the finding."""
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    source = open(os.path.join(repo, "scripts", "hires_sharpen_probe.py")).read()
    assert "best psnr at amount" in source and "best ssim at amount" in source
    assert "LOOKS best" in source, "the picture has to be asked for, not only the table"
    assert "psnr FALLS" in source and "psnr RISES" in source, "both verdicts have to be spelled out"


def test_the_diagnosis_and_the_correction_call_an_edge_the_same_thing():
    """One constant, imported in both places, or "the same criterion" stops being true."""
    from erayzer_core.model.erayzer import DEFAULT_TANGENT_MAX_STEP

    diagnosis = load_script("hires_slant_diagnosis.py")
    assert diagnosis.DEFAULT_TANGENT_MAX_STEP is DEFAULT_TANGENT_MAX_STEP
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    source = open(os.path.join(repo, "scripts", "hires_slant_diagnosis.py")).read()
    assert "default=DEFAULT_TANGENT_MAX_STEP" in source, "not a second copy of the number"


@pytest.mark.parametrize("u", [2, 3])
def test_the_tiling_shifts_default_to_what_the_code_did_before_them(u):
    """The two knobs exist to be measured, so their defaults have to be today, to the bit.

    A run started before they existed and a run started after it with the keys unset have to build
    the same model; otherwise the comparison the knobs are for compares two things at once.
    """
    from erayzer_core.model.erayzer import GaussiansUpsampler

    cfg = config(u)
    cfg.model.scaling_bias = -3.0
    cfg.model.scaling_max = -2.0
    cfg.model.opacity_bias = -2.0
    default = GaussiansUpsampler(cfg)

    explicit = config(u)
    explicit.model.scaling_bias = -3.0
    explicit.model.scaling_max = -2.0
    explicit.model.opacity_bias = -2.0
    explicit.model.tile_scale_log_shift = -math.log(u)
    explicit.model.tile_opacity_logit_shift = 0.0
    spelled_out = GaussiansUpsampler(explicit)

    for attribute in ("scaling_bias", "scaling_max", "opacity_bias"):
        assert getattr(default, attribute) == getattr(spelled_out, attribute), attribute
    # and that is literally the old expression, a - b, not a + (-b) rounded differently
    assert default.scaling_bias == -3.0 - math.log(u)
    assert default.scaling_max == -2.0 - math.log(u)
    assert default.opacity_bias == -2.0


@pytest.mark.parametrize("scale_shift,opacity_shift", [(-0.4, 0.0), (-math.log(2), 0.35), (0.0, -0.2)])
def test_the_tiling_shifts_move_both_bounds_and_the_opacity(scale_shift, opacity_shift):
    """The scale shift moves the bias and the cap together, the opacity shift moves the opacity."""
    from erayzer_core.model.erayzer import GaussiansUpsampler

    cfg = config(2)
    cfg.model.scaling_bias = -3.0
    cfg.model.scaling_max = -2.0
    cfg.model.opacity_bias = -2.0
    cfg.model.tile_scale_log_shift = scale_shift
    cfg.model.tile_opacity_logit_shift = opacity_shift
    upsampler = GaussiansUpsampler(cfg)

    assert upsampler.scaling_bias == pytest.approx(-3.0 + scale_shift)
    assert upsampler.scaling_max == pytest.approx(-2.0 + scale_shift)
    assert upsampler.opacity_bias == pytest.approx(-2.0 + opacity_shift)


@pytest.mark.parametrize("key", ["tile_scale_log_shift", "tile_opacity_logit_shift"])
def test_the_tiling_shifts_do_nothing_to_a_one_gaussian_per_pixel_model(key):
    """They describe how a coarse checkpoint is widened, so at u = 1 there is nothing to widen."""
    from erayzer_core.model.erayzer import GaussiansUpsampler

    cfg = config(1)
    cfg.model.scaling_bias = -3.0
    cfg.model.scaling_max = -2.0
    cfg.model.opacity_bias = -2.0
    plain = GaussiansUpsampler(cfg)
    cfg.model[key] = 1.5
    noisy = GaussiansUpsampler(cfg)

    for attribute in ("scaling_bias", "scaling_max", "opacity_bias"):
        assert getattr(plain, attribute) == getattr(noisy, attribute) == {
            "scaling_bias": -3.0, "scaling_max": -2.0, "opacity_bias": -2.0
        }[attribute]


@needs_gpu
def test_the_tiling_shifts_reach_the_predicted_gaussians(monkeypatch):
    """Through to_gs, which is what the renderer finally sees, and only where they should."""
    cfg = config(2)
    cfg.model.scaling_bias = -3.0
    cfg.model.scaling_max = -2.0
    cfg.model.opacity_bias = -2.0
    default_model = eucm_tests.build_model(cfg, monkeypatch)

    shifted = config(2)
    shifted.model.scaling_bias = -3.0
    shifted.model.scaling_max = -2.0
    shifted.model.opacity_bias = -2.0
    shifted.model.tile_opacity_logit_shift = 0.5
    shifted.model.tile_scale_log_shift = -0.3
    shifted_model = eucm_tests.build_model(shifted, monkeypatch)

    raw = torch.zeros(1, 4, CHANNELS, device="cuda")
    raw[..., SCALING_CHANNELS] = -4.0  # below the cap, so the bias decides
    raw[..., -1] = 0.7
    _, _, scale_a, _, opacity_a = default_model.upsampler.to_gs(raw)
    _, _, scale_b, _, opacity_b = shifted_model.upsampler.to_gs(raw)

    assert torch.allclose(scale_b - scale_a, torch.full_like(scale_a, math.log(2) - 0.3), atol=1e-6)
    assert torch.allclose(opacity_b - opacity_a, torch.full_like(opacity_a, 0.5), atol=1e-6)


@needs_gpu
@pytest.mark.parametrize(
    "raw_scaling,decided_by",
    [(5.0, "the cap"), (-4.0, "the bias")],
)
def test_the_predicted_gaussians_really_are_smaller(raw_scaling, decided_by, monkeypatch):
    """Through to_gs, in both regimes: a prediction the cap decides and one the bias decides.

    The cap case is the one that matters for a trained checkpoint and the one a test that only moves
    the bias cannot see. With bias -3.0 and cap -2.0, a raw 5.0 lands at 2.0 before the clamp and is
    cut to the cap, so only a cap that moved by log(u) can produce the factor of a half; a raw -4.0
    lands at -7.0 and is never clamped, so there only the bias can.
    """
    raw = torch.zeros(1, 4, CHANNELS, device="cuda")
    raw[..., SCALING_CHANNELS] = raw_scaling

    fine = to_gs_scaling(2, raw, monkeypatch)
    coarse = to_gs_scaling(1, raw, monkeypatch)
    if decided_by == "the cap":
        assert torch.allclose(coarse, torch.full_like(coarse, -2.0)), "the cap has to be what decides"
    else:
        assert torch.allclose(coarse, torch.full_like(coarse, -7.0)), "the bias has to be what decides"

    ratio = torch.exp(fine - coarse)
    assert torch.allclose(ratio, torch.full_like(ratio, 0.5), atol=1e-6)


# ---------------------------------------------------------------------------------------------------
# 4. the initialisation out of a one Gaussian per pixel checkpoint


def test_one_parent_channel_lands_in_exactly_its_four_children():
    """The index formula, checked by setting a single row and looking for it everywhere.

    The head output is read as 'b v n (ph pw c) -> b (v n ph pw) c', so channel c of pixel (i, j)
    is row ((i * pw + j) * C + c). After tiling with u, the same channel of the child (2i + di,
    2j + dj) is row (((2i + di) * 2pw + (2j + dj)) * C + c) and nothing else may carry the value.
    """
    ph = pw = 4
    channels = 5
    u = 2
    old = torch.zeros(ph * pw * channels, 3)
    i, j, c = 1, 3, 2
    old[(i * pw + j) * channels + c] = torch.tensor([7.0, -1.0, 0.5])

    new = train.tile_gaussian_head_weight(old, u, ph, pw)
    assert new.shape == (ph * u * pw * u * channels, 3)

    expected = {
        (((u * i + di) * (pw * u) + (u * j + dj)) * channels + c)
        for di in range(u)
        for dj in range(u)
    }
    nonzero = set(torch.nonzero(new.abs().sum(dim=1)).flatten().tolist())
    assert nonzero == expected
    for row in expected:
        assert torch.equal(new[row], old[(i * pw + j) * channels + c])


def test_every_parent_row_reaches_its_children_and_the_total_is_conserved():
    """Not one channel but all of them, so a formula that happens to work for one cannot pass."""
    ph, pw, channels, u = 2, 3, 4, 3
    old = torch.randn(ph * pw * channels, 2)
    new = train.tile_gaussian_head_weight(old, u, ph, pw)

    for i in range(ph):
        for j in range(pw):
            for c in range(channels):
                parent = old[(i * pw + j) * channels + c]
                for di in range(u):
                    for dj in range(u):
                        row = ((i * u + di) * (pw * u) + (j * u + dj)) * channels + c
                        assert torch.equal(new[row], parent), (i, j, c, di, dj)


def test_a_shape_that_cannot_be_explained_raises_instead_of_starting_from_noise():
    """A silent skip would leave the most important weight random and look like a resumed run."""
    model = torch.nn.Module()
    model.gs_per_pixel_sqrt = 2
    model.ph = model.pw = 8
    model.image_token_decoder = torch.nn.Sequential(
        torch.nn.Identity(), torch.nn.Linear(16, (8 * 2) ** 2 * CHANNELS, bias=False)
    )

    good = {train.GAUSSIAN_HEAD_WEIGHT: torch.randn(8 * 8 * CHANNELS, 16)}
    assert train.adapt_gaussian_head(good, model)[train.GAUSSIAN_HEAD_WEIGHT].shape == (
        (8 * 2) ** 2 * CHANNELS,
        16,
    )

    for bad in (torch.randn(8 * 8 * CHANNELS, 32), torch.randn(7 * 8 * CHANNELS, 16)):
        with pytest.raises(ValueError):
            train.adapt_gaussian_head({train.GAUSSIAN_HEAD_WEIGHT: bad}, model)


@needs_gpu
def test_a_checkpoint_resumed_through_build_model_is_rebuilt(monkeypatch):
    """training.resume_ckpt is how this run starts, so the rebuild has to sit on that path."""
    coarse = build(1, monkeypatch)
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "ckpt.pt")
        torch.save({"model": {f"module.{k}": v for k, v in coarse.state_dict().items()}}, path)

        cfg = config(2)
        cfg.model.class_name = "erayzer_core.model.erayzer.ERayZer"
        cfg.training.resume_ckpt = path
        fine = train.build_model(cfg, torch.device("cuda"), rank=1)

    old = coarse.image_token_decoder[1].weight
    new = fine.image_token_decoder[1].weight
    assert new.shape == (old.shape[0] * 4, old.shape[1])
    assert torch.equal(new, train.tile_gaussian_head_weight(old, 2, PATCH, PATCH))
    # everything that did not change shape came across untouched
    assert torch.equal(fine.mlp_fuse[1].weight, coarse.mlp_fuse[1].weight)


# ---------------------------------------------------------------------------------------------------
# 5. the property the index formula exists for: the picture survives the rebuild


def shuffled_pixels(weight, u, ph, pw):
    """The same weight values with the children assigned to the wrong parents.

    The control for the test below. Every channel keeps its own distribution, so the Gaussians are
    the same multiset as in the tiled head and only sit on the wrong rays; a tiled head that scored
    no better than this one would say the index formula carries no information.
    """
    rows, d = weight.shape
    channels = rows // (ph * u * pw * u)
    grid = weight.reshape(ph * u * pw * u, channels, d)
    order = torch.randperm(grid.shape[0], generator=torch.Generator().manual_seed(7))
    return grid[order].reshape(rows, d)


@needs_gpu
def test_the_tiled_model_renders_what_the_model_it_came_from_rendered(monkeypatch, capsys):
    """The whole point of the initialisation, measured where it matters, on the rendering.

    A randomly initialised model is a scene like any other as far as the renderer is concerned, so
    this does not need a trained checkpoint to be meaningful: the claim is that four children on
    their own sub pixel rays, each half the size of their parent, draw the picture the parent drew.
    The number to beat is the same model with the very same weight values assigned to the wrong sub
    pixels, which is what "the formula is right" has to mean.
    """
    coarse = build(1, monkeypatch)
    fine = build(2, monkeypatch)
    state = dict(coarse.state_dict())
    state = train.adapt_gaussian_head(state, fine)
    missing, unexpected = fine.load_state_dict(state, strict=False)
    assert not unexpected

    control = build(2, monkeypatch)
    control.load_state_dict(state, strict=False)
    with torch.no_grad():
        control.image_token_decoder[1].weight.copy_(
            shuffled_pixels(fine.image_token_decoder[1].weight, 2, PATCH, PATCH)
        )

    # the second control the plan names: a model that shares nothing with the parent
    torch.manual_seed(12345)
    stranger = eucm_tests.build_model(config(2), monkeypatch)

    with torch.no_grad():
        low = coarse(batch(1)).render.clamp(0, 1)
        high = fine(batch(2)).render.clamp(0, 1)
        wrong = control(batch(2)).render.clamp(0, 1)
        other = stranger(batch(2)).render.clamp(0, 1)

    b, v, c, h, w = low.shape
    upsampled = F.interpolate(
        low.reshape(b * v, c, h, w), scale_factor=2, mode="bilinear", align_corners=False
    ).reshape(b, v, c, h * 2, w * 2)

    tiled_psnr = psnr(high, upsampled)
    control_psnr = psnr(wrong, upsampled)
    stranger_psnr = psnr(other, upsampled)
    downsampled = F.avg_pool2d(high.reshape(b * v, c, h * 2, w * 2), 2).reshape(b, v, c, h, w)
    down_psnr = psnr(downsampled, low)
    with capsys.disabled():
        print(
            f"\n  tiled head vs upsampled parent:            {tiled_psnr:.2f} dB"
            f"\n  shuffled head vs upsampled parent:         {control_psnr:.2f} dB"
            f"\n  unrelated model vs upsampled parent:       {stranger_psnr:.2f} dB"
            f"\n  tiled head averaged back down vs parent:   {down_psnr:.2f} dB"
        )

    assert low.std().item() > 1e-4, "a blank rendering would make this test vacuous"
    assert tiled_psnr > control_psnr + 3.0
    assert tiled_psnr > stranger_psnr + 3.0
    assert down_psnr > control_psnr + 3.0


# ---------------------------------------------------------------------------------------------------
# 5b. the colour skip


@needs_gpu
def test_there_is_no_colour_skip_with_one_gaussian_per_pixel(monkeypatch):
    """Otherwise it would be a parameter a u = 1 checkpoint does not have and cannot explain."""
    model = build(1, monkeypatch)
    assert model.color_skip is None
    assert not any("color_skip" in name for name in dict(model.named_parameters()))


@needs_gpu
def test_the_colour_skip_starts_at_exactly_zero_and_then_learns(monkeypatch):
    """Zero at step 0, so a resumed checkpoint renders what it rendered, and it gets gradient.

    Both halves matter. A skip that started anywhere else would throw away the colours the
    checkpoint already knows, and a skip that never receives gradient would be decoration.
    """
    model = build(2, monkeypatch)
    assert torch.equal(model.color_skip.weight, torch.zeros_like(model.color_skip.weight))

    blind = build(2, monkeypatch)
    blind.load_state_dict(model.state_dict(), strict=True)
    blind.color_skip = None  # the same model without the skip at all
    data = batch(2)
    with torch.no_grad():
        assert torch.equal(model(data).render, blind(data).render)

    result = model(data)
    result.render.square().mean().backward()
    grad = model.color_skip.weight.grad
    assert grad is not None and grad.abs().sum().item() > 0

    # and once it is not zero any more it really changes the picture
    with torch.no_grad():
        model.color_skip.weight.copy_(torch.eye(3, device=model.color_skip.weight.device) * 0.5)
        moved = model(data).render
    assert not torch.equal(moved, blind(data).render)


@needs_gpu
def test_the_colour_skip_reads_the_pixel_its_own_gaussian_sits_on(monkeypatch):
    """A skip wired to the wrong sub pixel would learn, and learn the wrong thing.

    One channel of one high resolution pixel is moved; exactly the Gaussian of that pixel, in the
    Gaussian order 'b (v hh ww ph pw) c', may see a different DC colour.
    """
    model = build(2, monkeypatch)
    with torch.no_grad():
        model.color_skip.weight.copy_(torch.eye(3, device="cuda"))

    data = batch(2)
    hh, gph = model.hh, model.gph
    y, x = 5, 11  # inside the first view, not on a block boundary
    other = dict(data)
    other["image_hr"] = data["image_hr"].clone()
    other["image_hr"][0, 0, 1, y, x] += 0.5

    def dc_colors(sample):
        with torch.no_grad():
            return model(sample).gaussians[0].get_features[:, 0, :].cpu()

    model.config.inference = True  # so result.gaussians is built
    before, after = dc_colors(data), dc_colors(other)
    model.config.inference = False

    changed = torch.nonzero((before - after).abs().sum(dim=1)).flatten().tolist()
    expected = ((y // gph * model.ww + x // gph) * gph + y % gph) * gph + x % gph
    assert changed == [expected], f"{changed} changed, expected only {expected}"


# ---------------------------------------------------------------------------------------------------
# 6. the loss never gets to interpolate the target


def loss_config(u, camera_model="pinhole"):
    return edict(
        {
            "model": {"camera_model": camera_model, "gs_per_pixel_sqrt": u},
            "training": {"l2_loss_weight": 1.0, "perceptual_loss_weight": 0.0},
        }
    )


def test_the_loss_refuses_a_target_it_would_have_to_interpolate():
    """train.compute_loss used to upsample silently, which would score blur against blur."""
    pred = torch.rand(1, 2, 3, 32, 32)
    small = torch.rand(1, 2, 3, 16, 16)
    result = edict(render=pred, target_image=small, fxfycxcy_target=torch.zeros(1, 2, 4))

    with pytest.raises(ValueError, match="image_hr"):
        train.compute_loss(result, {"image": small}, loss_config(2), edict())

    # the same mismatch is still interpolated for a one Gaussian per pixel run, unchanged
    metrics = train.compute_loss(result, {"image": small}, loss_config(1), edict())
    assert torch.isfinite(metrics.loss)


@needs_gpu
def test_the_evaluation_rebuilds_the_head_the_same_way(monkeypatch):
    """evaluate.py has its own build_model, and without the rebuild it cannot load the checkpoint.

    This is the step 0 measurement: the coarse checkpoint scored through the fine model. Before the
    rebuild reached this entry point, load_state_dict raised on the shape of the head and the run
    could not even start.
    """
    import evaluate

    coarse = build(1, monkeypatch)
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "ckpt.pt")
        torch.save({"model": coarse.state_dict()}, path)

        cfg = config(2)
        cfg.model.class_name = "erayzer_core.model.erayzer.ERayZer"
        cfg.evaluation = edict({"checkpoint_path": path, "out_dir": tmp})
        fine = evaluate.build_model(cfg, torch.device("cuda"), rank=1)

    assert torch.equal(
        fine.image_token_decoder[1].weight,
        train.tile_gaussian_head_weight(coarse.image_token_decoder[1].weight, 2, PATCH, PATCH),
    )


def test_score_views_is_the_expression_the_evaluation_always_used():
    """One scoring function for both resolutions, and it has to be the old one to the bit."""
    import evaluate

    g = torch.Generator().manual_seed(4)
    pred = torch.rand(2, 3, 3, 8, 8, generator=g)
    target = torch.rand(2, 3, 3, 8, 8, generator=g)
    mask = (torch.rand(2, 3, 1, 8, 8, generator=g) > 0.3).float()

    b, v, c, h, w = pred.shape
    old_masked = ((pred - target).pow(2) * mask).flatten(2).sum(2) / (
        mask.flatten(2).sum(2) * c
    ).clamp_min(1.0)
    old_plain = (pred - target).pow(2).flatten(2).mean(dim=2)

    assert torch.equal(evaluate.score_views(pred, target, mask), old_masked)
    assert torch.equal(evaluate.score_views(pred, target, None), old_plain)


def test_the_coarse_camera_scales_only_the_lengths():
    """fx, fy, cx, cy are pixels and halve with the image; alpha and beta are shape and do not."""
    import evaluate

    fine = torch.tensor([[200.0, 200.0, 256.0, 256.0, 0.62, 1.0]])
    coarse = evaluate.coarse_camera(fine, 2)
    assert torch.equal(coarse[0, :4], torch.tensor([100.0, 100.0, 128.0, 128.0]))
    assert torch.equal(coarse[0, 4:], fine[0, 4:])
    assert torch.equal(fine, torch.tensor([[200.0, 200.0, 256.0, 256.0, 0.62, 1.0]])), "no aliasing"


def test_the_caveat_travels_with_the_number_and_fits_the_path():
    """Whoever reads psnr_lowres later never saw the conversation it was asked for in.

    And the caveat has to be true of the run that printed it. The resampled target applies only
    where the loader builds the coarse frame by averaging the fine one, which is the camera
    augmentation; on the plain path the coarse frame is bit for bit what a coarse run reads, and
    claiming otherwise would make a real result look smaller than it is.
    """
    import evaluate

    plain = evaluate.lowres_caveat(edict({"dataset": {"camera_augmentation": False}}))
    augmented = evaluate.lowres_caveat(edict({"dataset": {"camera_augmentation": True}}))

    for text in (plain, augmented):
        assert "averaging a rendering" in text.lower(), "the one effect that always applies"
    assert "resampl" in augmented and evaluate.LOWRES_CAVEAT_RESAMPLED_TARGET in augmented
    assert evaluate.LOWRES_CAVEAT_RESAMPLED_TARGET not in plain
    assert len(plain) < len(augmented)
    # a config without a dataset section must not crash and must not claim the extra effect
    assert evaluate.lowres_caveat(edict({})) == plain

    source = open(
        os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "evaluate.py")
    ).read()
    written = source.index('handle.write(f"\\n# {lowres_caveat(config)}\\n")')
    printed = source.index('print(f"note: {lowres_caveat(config)}")')
    assert written < printed, "metrics.txt and the console both carry it"


@needs_gpu
def test_the_model_hands_over_the_coarse_target_as_well(monkeypatch):
    """The lowres column is scored against the real coarse frame, which only the model can gather.

    The target views are a random subset, and the padding to ten views happens inside the forward
    pass, so re-deriving the subset outside it would be a second implementation of the same gather.
    """
    coarse_model = build(1, monkeypatch)
    model = build(2, monkeypatch)
    data = batch(2)

    assert "target_image_lowres" not in coarse_model(batch(1))
    result = model(data)
    assert result.target_image_lowres.shape[-2:] == (IMAGE, IMAGE)
    assert result.target_image.shape[-2:] == (IMAGE * 2, IMAGE * 2)
    assert result.target_image_lowres.shape[:2] == result.target_image.shape[:2]
    # the very views the rendering covers, taken out of the low resolution batch field
    expected = data["image"][torch.arange(1, device="cuda")[:, None], result.target_idx]
    assert torch.equal(result.target_image_lowres, expected)


@needs_gpu
def test_a_checkpoint_from_the_middle_of_a_run_is_enough(monkeypatch):
    """The measurement happens on a last.pt written at step 1500, not on a finished run.

    Such a file carries the optimizer and the scheduler next to the weights and its param_groups
    belong to the six group partition of this branch. Nothing in the two entry points may need any
    of that: they read the weights and the run's own config and nothing else.
    """
    import evaluate

    model = build(2, monkeypatch)
    optimizer = train.configure_optimizer(model, 0.05, 1e-4, (0.9, 0.95))
    scheduler = train.configure_lr_scheduler(optimizer, 20000, 100, head_lr_scale=2.0)
    cfg = config(2)
    cfg.model.class_name = "erayzer_core.model.erayzer.ERayZer"

    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "last.pt")
        train.save_checkpoint(path, model, optimizer, scheduler, 1500, 375, cfg)
        saved = torch.load(path, map_location="cpu")
        assert saved["step"] == 1500 and len(saved["optimizer"]["param_groups"]) == 6

        cfg.evaluation = edict({"checkpoint_path": path, "out_dir": tmp})
        loaded = evaluate.build_model(cfg, torch.device("cuda"), rank=1)

    assert torch.equal(
        loaded.image_token_decoder[1].weight, model.image_token_decoder[1].weight
    ), "a mid run checkpoint of a fine head loads as it is, with no rebuild"
    assert torch.equal(loaded.color_skip.weight, model.color_skip.weight)


def write_eval_config(tmp, model_config, data_root, checkpoint, out_dir):
    """A config.yaml evaluate.main() can be pointed at, for the tiny model on the tiny fixture."""
    import yaml

    data = {
        "inference": False,
        "model": dict(train._to_plain(model_config.model), class_name="erayzer_core.model.erayzer.ERayZer"),
        "dataset": {
            "name": "tartanair",
            "eval_path": str(data_root),
            "camera_name": "lcam_fish",
            "camera_augmentation": False,
        },
        "training": {
            "num_views": 3,
            "num_input_views": 2,
            "num_target_views": 1,
            "batch_size_per_gpu": 1,
            "num_workers": 0,
            "use_amp": False,
            "grad_checkpoint_every": 1,
            "view_selector": {"type": "uniform"},
        },
        "evaluation": {
            "checkpoint_path": str(checkpoint),
            "out_dir": str(out_dir),
            "max_batches": 1,
            "save_examples": 0,
        },
    }
    path = os.path.join(tmp, "config.yaml")
    with open(path, "w", encoding="utf-8") as handle:
        yaml.safe_dump(data, handle)
    return path


@needs_gpu
def test_the_lowres_column_is_scored_against_the_real_coarse_frames(tiny_root, monkeypatch):
    """psnr_lowres is the number that decides whether the finer head earned its place.

    Its meaning rests on two wires nothing else in this suite touches: the prediction has to be the
    box average of the fine rendering, and the target has to be the REAL frame at the coarse
    resolution, the one the tokenizer read, not a downsampling of the fine target. Scoring against
    the downsampled fine target would quietly remove the resampling difference between the two
    resolutions from the number and make it incomparable with every number measured before the
    finer head existed, while still printing a plausible value. It survived the whole suite until a
    review mutated exactly that line.

    So this runs evaluate.main() end to end on the tiny fixture and looks at what the scoring
    function was actually handed, which is the only place the two claims are visible.
    """
    import evaluate
    from training.datasets import build_dataset as build_config_dataset

    recorded = []
    real_score_views = evaluate.score_views

    def recording(pred, target, mask):
        recorded.append((pred.detach().cpu().clone(), target.detach().cpu().clone(), mask))
        return real_score_views(pred, target, mask)

    monkeypatch.setattr(evaluate, "score_views", recording)

    cfg = config(2, views=3, inputs=2)
    cfg.model.image_tokenizer.image_size = 32
    cfg.model.image_tokenizer.patch_size = 16
    cfg.model.target_image = {"height": 32, "width": 32}

    with tempfile.TemporaryDirectory() as tmp:
        model = eucm_tests.build_model(cfg, monkeypatch)
        checkpoint = os.path.join(tmp, "ckpt.pt")
        torch.save({"model": model.state_dict()}, checkpoint)
        out_dir = os.path.join(tmp, "out")
        config_path = write_eval_config(tmp, cfg, tiny_root, checkpoint, out_dir)

        monkeypatch.setattr(sys, "argv", ["evaluate.py", "--config", config_path])
        torch.manual_seed(0)
        evaluate.main()

        assert len(recorded) == 2, "one scoring at each resolution"
        (fine_pred, fine_target, _), (low_pred, low_target, low_mask) = recorded

        # 1. the coarse prediction is the fine rendering averaged down, and nothing else
        b, v, c, h, w = fine_pred.shape
        expected = F.avg_pool2d(fine_pred.reshape(b * v, c, h, w), 2).reshape(low_pred.shape)
        assert torch.equal(low_pred, expected)

        # 2. the coarse target is NOT the fine target averaged down. On the plain path the two
        # resolutions are two LANCZOS resamples of one source, so a run that scored against the
        # downsampled fine target would be scoring against a picture the model never had to match.
        downsampled = F.avg_pool2d(fine_target.reshape(b * v, c, h, w).float(), 2).reshape(
            low_target.shape
        )
        assert not torch.equal(low_target.float(), downsampled.float())

        # 3. and it IS one of the real coarse frames the loader produced
        dataset = build_config_dataset(train.load_config(config_path, []), split="eval")
        torch.manual_seed(0)
        pyrandom.seed(0)
        frames = dataset[0]["image"].float()
        for view in range(low_target.shape[1]):
            target = low_target[0, view].float()
            assert any(
                torch.allclose(target, frames[index].clamp(0, 1))
                for index in range(frames.shape[0])
            ), f"coarse target view {view} is not any frame the loader read"

        # 4. the mask, when there is one, belongs to the coarse resolution
        if low_mask is not None:
            assert low_mask.shape[-2:] == low_target.shape[-2:]

        with open(os.path.join(out_dir, "metrics.txt"), encoding="utf-8") as handle:
            metrics = handle.read()
        assert "psnr_lowres" in metrics and "lowres_size: 32" in metrics


def record_scoring(monkeypatch):
    """Capture what evaluate.score_views was handed, in call order."""
    import evaluate

    calls = []
    real = evaluate.score_views

    def wrapper(pred, target, mask):
        calls.append((pred.detach().cpu().clone(), target.detach().cpu().clone()))
        return real(pred, target, mask)

    monkeypatch.setattr(evaluate, "score_views", wrapper)
    return calls


@needs_gpu
def test_on_the_plain_path_the_lowres_target_is_the_very_target_a_coarse_run_gets(
    tiny_root, monkeypatch
):
    """psnr_lowres and the old numbers are scored against the SAME pixels, bit for bit.

    This decides how the lowres column may be read. The caveat printed beside it names two ways it
    differs from an old measurement, and the second of them, that the coarse frame and the fine
    frame are two resamplings of one source, is true only where the loader builds the coarse frame
    by averaging the fine one. On the plain path, which is the one every holdout number comes from,
    it does not: the two resolutions are two independent LANCZOS resamples on one geometry, the
    coarse one is bit for bit what a u = 1 run reads, and the model hands both runs the same
    expression, image_data_all[batch_idx, target_idx]. So on that path only the averaging remains.

    A caveat that claims an effect which is not there makes a real result look smaller than it is,
    which is why this is measured rather than reasoned about.
    """
    cfg = config(1, views=3, inputs=2)
    cfg.model.image_tokenizer.image_size = 32
    cfg.model.image_tokenizer.patch_size = 16
    cfg.model.target_image = {"height": 32, "width": 32}

    calls = record_scoring(monkeypatch)
    with tempfile.TemporaryDirectory() as tmp:
        run_evaluation(tmp, cfg, tiny_root, monkeypatch)
    assert len(calls) == 1, "a coarse run scores once"
    coarse_target = calls[0][1]

    cfg.model.gs_per_pixel_sqrt = 2
    calls.clear()
    with tempfile.TemporaryDirectory() as tmp:
        run_evaluation(tmp, cfg, tiny_root, monkeypatch)
    assert len(calls) == 2, "a fine run scores at both resolutions"
    fine_target, lowres_target = calls[0][1], calls[1][1]

    # the claim
    assert torch.equal(lowres_target, coarse_target)
    # and it is not vacuous: the fine run really did score something else as well
    assert fine_target.shape[-1] == 2 * coarse_target.shape[-1]
    assert not torch.equal(
        F.avg_pool2d(fine_target.flatten(0, 1), 2).reshape(lowres_target.shape), lowres_target
    ), "the coarse frame is its own resample, not the fine one averaged down"


@needs_gpu
def test_on_the_augmented_path_the_two_targets_really_do_differ(tiny_root, monkeypatch):
    """The other half of the claim: where the loader averages, the caveat's second effect is real.

    The augmented path runs ONE remap at the fine size and box averages it down, so its coarse
    frame is not the one a u = 1 run reads. That is the case the caveat was written for, and the
    case the holdout is not measured in.
    """
    one = sample_at(tiny_root, 1)
    two = sample_at(tiny_root, 2)
    assert not torch.equal(two["image"], one["image"]), "the augmented coarse frame is a different resample"
    assert torch.equal(two["image"], F.avg_pool2d(two["image_hr"], 2))

    plain_one = plain_sample(tiny_root, 1)
    plain_two = plain_sample(tiny_root, 2)
    assert torch.equal(plain_two["image"], plain_one["image"]), "the plain coarse frame is not"


@needs_gpu
def test_ssim_is_scored_on_the_same_pixels_as_the_psnr_beside_it(tiny_root, monkeypatch):
    """Alex asked for SSIM, and a row's psnr and ssim have to describe the same rendering.

    The same wiring question as for psnr_lowres, asked of the second metric: at each resolution the
    SSIM has to be handed the same prediction, the same target and the same mask the mse at that
    resolution got. A column that quietly scored different pixels would still print a plausible
    number, and the two columns of a row would then be about two different things.
    """
    import evaluate

    pairs = []
    real_views, real_ssim = evaluate.score_views, evaluate.score_ssim

    def record(kind, real):
        def wrapper(pred, target, mask):
            pairs.append((kind, pred.detach().cpu().clone(), target.detach().cpu().clone(),
                          None if mask is None else mask.detach().cpu().clone()))
            return real(pred, target, mask)

        return wrapper

    monkeypatch.setattr(evaluate, "score_views", record("mse", real_views))
    monkeypatch.setattr(evaluate, "score_ssim", record("ssim", real_ssim))

    cfg = config(2, views=3, inputs=2)
    cfg.model.image_tokenizer.image_size = 32
    cfg.model.image_tokenizer.patch_size = 16
    cfg.model.target_image = {"height": 32, "width": 32}

    with tempfile.TemporaryDirectory() as tmp:
        metrics, summary = run_evaluation(tmp, cfg, tiny_root, monkeypatch)

    # the order of the loop: fine mse, fine ssim, coarse mse, coarse ssim
    assert [kind for kind, *_ in pairs] == ["mse", "ssim", "mse", "ssim"]
    for resolution in (0, 2):
        _, mse_pred, mse_target, mse_mask = pairs[resolution]
        _, ssim_pred, ssim_target, ssim_mask = pairs[resolution + 1]
        assert torch.equal(mse_pred, ssim_pred)
        assert torch.equal(mse_target, ssim_target)
        if mse_mask is None:
            assert ssim_mask is None
        else:
            assert torch.equal(mse_mask, ssim_mask)
    # and the two resolutions really are two different resolutions
    assert pairs[0][1].shape[-1] == 2 * pairs[2][1].shape[-1]

    assert "ssim: " in metrics and "ssim_lowres: " in metrics
    header = summary.splitlines()[0]
    assert header.split(",") == [
        "basename", "mse", "psnr", "ssim", "mse_lowres", "psnr_lowres", "ssim_lowres",
        "RPA@5", "RPA@15", "RPA@30",
    ]
    values = {
        line.split(": ")[0]: line.split(": ")[1]
        for line in metrics.splitlines()
        if ": " in line and not line.startswith("#")
    }
    assert -1.0 <= float(values["ssim"]) <= 1.0
    assert -1.0 <= float(values["ssim_lowres"]) <= 1.0


def test_a_pinhole_run_scores_ssim_without_a_mask():
    """score_ssim has to survive the mask being None, which is every pinhole evaluation."""
    import evaluate

    g = torch.Generator().manual_seed(11)
    pred = torch.rand(1, 2, 3, 16, 16, generator=g)
    target = pred.clone()
    assert torch.allclose(evaluate.score_ssim(pred, target, None), torch.ones(1, 2), atol=1e-5)

    target = torch.rand(1, 2, 3, 16, 16, generator=g)
    values = evaluate.score_ssim(pred, target, None)
    assert values.shape == (1, 2) and (values < 0.5).all(), "noise against noise is not similar"


def run_evaluation(tmp, model_config, data_root, monkeypatch, **overrides):
    """One evaluate.main() on the tiny fixture, returning its metrics.txt and summary.csv."""
    import evaluate

    model = eucm_tests.build_model(model_config, monkeypatch)
    checkpoint = os.path.join(tmp, "ckpt.pt")
    torch.save({"model": model.state_dict()}, checkpoint)
    out_dir = os.path.join(tmp, "out")
    config_path = write_eval_config(tmp, model_config, data_root, checkpoint, out_dir)

    argv = ["evaluate.py", "--config", config_path]
    for key, value in overrides.items():
        argv += ["-s", key.replace("__", "."), str(value)]
    monkeypatch.setattr(sys, "argv", argv)
    torch.manual_seed(0)
    evaluate.main()

    with open(os.path.join(out_dir, "metrics.txt"), encoding="utf-8") as handle:
        metrics = handle.read()
    with open(os.path.join(out_dir, "summary.csv"), encoding="utf-8") as handle:
        summary = handle.read()
    return metrics, summary


@needs_gpu
def test_the_evaluation_does_not_repeat_the_dataset(tiny_root, monkeypatch):
    """data_repeat multiplies the work and changes no number, so an evaluation must ignore it.

    An evaluation reports one row per scene: the rows are keyed by the trajectory and the first one
    wins, so every further pass over the same trajectory is rendered, scored and then thrown away.
    The training config of this project sets data_repeat to 100, and a run that inherits it does a
    hundred times the work for the numbers of the first pass. This measures both halves of the
    claim: the forward pass runs once per scene whatever data_repeat says, and the numbers are the
    same ones.
    """
    from erayzer_core.model.erayzer import ERayZer

    forwards = []
    real_forward = ERayZer.forward
    monkeypatch.setattr(
        ERayZer, "forward", lambda self, *a, **kw: (forwards.append(1), real_forward(self, *a, **kw))[1]
    )

    cfg = config(1, views=3, inputs=2)
    cfg.model.image_tokenizer.image_size = 32
    cfg.model.image_tokenizer.patch_size = 16
    cfg.model.target_image = {"height": 32, "width": 32}

    results = {}
    for repeat in (1, 5):
        forwards.clear()
        with tempfile.TemporaryDirectory() as tmp:
            metrics, summary = run_evaluation(
                tmp, cfg, tiny_root, monkeypatch, data_repeat=repeat, evaluation__max_batches=0
            )
        results[repeat] = (metrics, summary, len(forwards))

    assert results[1][2] == results[5][2] == 1, "one scene, one forward pass, whatever data_repeat is"
    assert results[1][1] == results[5][1], "the per scene numbers are the same ones"
    assert "data_repeat_ignored: 5" in results[5][0]
    assert "data_repeat_ignored: 1" in results[1][0]
    assert "scenes: 1" in results[1][0]


@needs_gpu
def test_the_evaluation_draws_no_fly_through_video(tiny_root, monkeypatch):
    """Thirty interpolated frames per sample that nothing here reads, six times the scored ones.

    The forward pass used to draw them whenever config.evaluation was set at all, which an
    evaluation always sets. It is the single most expensive thing in the pass and the metric does
    not depend on it, so it is off unless somebody asks, and asking still works.
    """
    from erayzer_core.model.erayzer import ERayZer

    videos = []
    real_video = ERayZer.render_images_video
    monkeypatch.setattr(
        ERayZer,
        "render_images_video",
        lambda self, *a, **kw: (videos.append(1), real_video(self, *a, **kw))[1],
    )

    cfg = config(1, views=3, inputs=2)
    cfg.model.image_tokenizer.image_size = 32
    cfg.model.image_tokenizer.patch_size = 16
    cfg.model.target_image = {"height": 32, "width": 32}

    with tempfile.TemporaryDirectory() as tmp:
        metrics, quiet = run_evaluation(tmp, cfg, tiny_root, monkeypatch)
    assert videos == [], "an evaluation must not render the fly through"
    assert "render_video: False" in metrics

    # three target views, so the interpolated trajectory has something to interpolate
    cfg.training.num_views = 4
    cfg.training.num_input_views = 2
    cfg.training.num_target_views = 2
    with tempfile.TemporaryDirectory() as tmp:
        metrics, loud = run_evaluation(
            tmp, cfg, tiny_root, monkeypatch, evaluation__render_video="true"
        )
    assert len(videos) == 1, "and it has to still be reachable on request"
    assert "render_video: True" in metrics


@needs_gpu
def test_the_viewer_and_inference_keep_their_video(monkeypatch):
    """The narrowing must not reach the paths that exist to produce a video."""
    from erayzer_core.model.erayzer import ERayZer

    videos = []
    real_video = ERayZer.render_images_video
    monkeypatch.setattr(
        ERayZer,
        "render_images_video",
        lambda self, *a, **kw: (videos.append(1), real_video(self, *a, **kw))[1],
    )

    model = build(1, monkeypatch, views=4)
    data = batch(1, views=4)

    model(data, create_visual=True)
    assert len(videos) == 1, "the viewer sets create_visual"
    model(data, render_video=True)
    assert len(videos) == 2, "and the explicit flag still works"

    model.config.inference = True
    model(data)
    assert len(videos) == 3, "inference draws it too"
    model.config.inference = False

    model.config.evaluation = {"out_dir": "", "checkpoint_path": ""}
    result = model(data)
    assert len(videos) == 3, "a plain evaluation does not"
    assert len(result.gaussians) == 1, "but it still gets the Gaussians it reads"
    assert result.pixelalign_xyz is not None


def test_the_evaluation_refuses_the_same_interpolation():
    """evaluate.py scores on its own copy of that branch, and it is the number the run is judged by."""
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    source = open(os.path.join(repo, "evaluate.py")).read()
    guard = source.index('config.model.get("gs_per_pixel_sqrt", 1)) > 1')
    assert guard < source.index("target = F.interpolate("), "the guard has to come first"


@needs_gpu
def test_a_whole_step_takes_its_loss_at_the_high_resolution(monkeypatch):
    """End to end: the shapes agree, so the guard above never fires on the real path."""
    model = build(2, monkeypatch)
    data = batch(2)
    result = model(data)
    metrics = train.compute_loss(result, data, loss_config(2), edict())

    assert result.render.shape == result.target_image.shape
    assert result.render.shape[-2:] == (IMAGE * 2, IMAGE * 2)
    assert torch.isfinite(metrics.loss)
    metrics.loss.backward()
    assert model.image_token_decoder[1].weight.grad.abs().sum().item() > 0


def test_the_mask_from_the_batch_is_only_used_when_it_fits():
    """batch["data_mask"] is the low resolution one; taking it at face value would broadcast wrongly."""
    pred = torch.rand(1, 2, 3, 32, 32)
    target = torch.rand(1, 2, 3, 32, 32)
    result = edict(render=pred, target_image=target, fxfycxcy_target=torch.zeros(1, 2, 4))
    batch_fields = {"image": target, "data_mask": torch.ones(1, 2, 1, 16, 16)}

    metrics = train.compute_loss(result, batch_fields, loss_config(2), edict())
    assert metrics.mask_fraction.item() == 1.0, "the low resolution mask must have been ignored"


# ---------------------------------------------------------------------------------------------------
# 7. the loader: 256 and 512 of one and the same camera


@pytest.fixture(scope="module")
def tiny_root():
    with tempfile.TemporaryDirectory() as tmp:
        aug_tests.write_trajectory(tmp, [aug_tests.synthetic_fisheye(seed=i) for i in range(3)])
        yield tmp


def sample_at(root, u, seed=5, **kwargs):
    data = aug_tests.build_dataset(
        root,
        camera_augmentation=True,
        camera_aug_per_view_fraction=0.0,
        gs_per_pixel_sqrt=u,
        **kwargs,
    )
    pyrandom.seed(seed)
    return data[0]


def test_the_loader_gives_both_resolutions_of_the_same_camera(tiny_root):
    """One remap at 2 * image_size, the low resolution image is the box average of it.

    The normalized intrinsics have to be the same number for both resolutions, because fx and cx of
    `remap_views` both scale with the output size; that is what makes a 512 rendering of a camera
    read off 256 pixel images meaningful at all.
    """
    one = sample_at(tiny_root, 1)
    two = sample_at(tiny_root, 2)

    assert one["image"].shape == (2, 3, 32, 32)
    assert two["image"].shape == (2, 3, 32, 32)
    assert two["image_hr"].shape == (2, 3, 64, 64)
    assert two["data_mask"].shape == (2, 1, 32, 32)
    assert two["data_mask_hr"].shape == (2, 1, 64, 64)

    assert two["aug_fov_true"].item() == one["aug_fov_true"].item(), "the same drawn camera"
    assert two["aug_model"].item() == one["aug_model"].item()
    assert torch.allclose(two["fxfycxcy"], one["fxfycxcy"], rtol=1e-6, atol=0.0)

    # the low resolution image is the fine one averaged down, not a second resampling
    assert torch.equal(two["image"], F.avg_pool2d(two["image_hr"], 2))


def test_the_low_resolution_image_is_the_one_the_checkpoint_was_trained_on(tiny_root, capsys):
    """How far the one remap path moves the image the tokenizer reads, at the real image size.

    A `u = 1` run samples the source into a 2 * 256 intermediate and averages that down; a `u = 2`
    run samples into a 2 * 512 one, averages to 512 and averages again to 256. Both are box averages
    of bilinear samples of the same 1000 pixel source, taken at different sample densities, so they
    differ by a resampling rounding and not by content. The plan expected over 45 dB; measured here
    it is around 43 on this synthetic fixture and 42 on a real `lcam_fish` frame, which is an RMS
    error of about two levels out of 255. Below 40 would mean something other than rounding.

    Run at the real 256, deliberately: the number shrinks with the output size, because a small
    output averages more source pixels per output pixel and the two densities then disagree more
    (33.9 dB at 32 pixels, 40.7 at 128, 43.5 at 256 on this fixture).
    """
    one = sample_at(tiny_root, 1, image_size=256)
    two = sample_at(tiny_root, 2, image_size=256)
    quality = psnr(two["image"], one["image"])
    with capsys.disabled():
        print(f"\n  tokenizer image, one remap against two: {quality:.2f} dB")
    assert quality > 40.0, f"{quality:.1f} dB between the two paths is a different picture"


def test_the_fine_mask_agrees_with_the_one_the_low_resolution_run_uses(tiny_root):
    """The fine mask is the one the loss uses, the coarse one is its box average by construction.

    The comparison against a `u = 1` run is at the real image size on purpose. Both masks are the
    same analytic valid region, decided per supersampled pixel and averaged down, so they can only
    disagree on the ring where the region ends, and that ring is a larger share of a small image
    (1.6 percent of the pixels at 32, 0.15 percent at 256).
    """
    coarse = sample_at(tiny_root, 2)
    assert torch.equal(coarse["data_mask"], (F.avg_pool2d(coarse["data_mask_hr"], 2) > 0.999).float())

    one = sample_at(tiny_root, 1, image_size=256)
    two = sample_at(tiny_root, 2, image_size=256)
    assert 0.0 < one["data_mask"].mean().item() < 1.0, "a full or empty mask would be vacuous"
    agreement = (two["data_mask"] == one["data_mask"]).float().mean().item()
    assert agreement > 0.998, f"only {agreement:.4f} of the mask agrees with the u = 1 loader"


def plain_sample(root, u, seed=5, **kwargs):
    """A sample from the path without the camera augmentation, the one the holdout is measured on."""
    data = aug_tests.build_dataset(root, camera_augmentation=False, gs_per_pixel_sqrt=u, **kwargs)
    pyrandom.seed(seed)
    return data[0]


def test_the_plain_path_delivers_the_high_resolution_frames_too(tiny_root):
    """Every holdout number of this project comes from this path, so it has to work at u > 1.

    The two resolutions are independent LANCZOS resamples of the same stored frame on the same crop.
    The low resolution one therefore has to be bit for bit what a u = 1 run gets, which is the whole
    point of resampling twice instead of averaging the fine one down: measuring the finer head on
    the holdout then changes one thing and not two.
    """
    one = plain_sample(tiny_root, 1)
    two = plain_sample(tiny_root, 2)

    assert "image_hr" not in one, "a u = 1 run must not pay for a second resize"
    assert two["image_hr"].shape == (2, 3, 64, 64)
    assert two["image"].shape == one["image"].shape == (2, 3, 32, 32)
    assert torch.equal(two["image"], one["image"]), "the tokenizer image has to be untouched"
    assert torch.equal(two["fxfycxcy"], one["fxfycxcy"]), "one camera, two resolutions"
    assert "data_mask" not in two and "data_mask_hr" not in two


def test_the_plain_path_refuses_to_invent_pixels(tiny_root):
    """A source smaller than image_size * u has no fine image, and upsampling one would be a lie."""
    with pytest.raises(ValueError, match="no real image"):
        plain_sample(tiny_root, 2, image_size=512)


def test_the_fine_frame_is_a_resample_and_not_an_upsample(tiny_root):
    """Averaging the fine frame down has to land near the low resolution one but not on it.

    Equal to the bit would mean the fine frame was built from the coarse one, far away would mean
    the two describe different crops. The distance is the difference between two sampling densities
    of one LANCZOS resample, which is a rounding.
    """
    two = plain_sample(tiny_root, 2)
    averaged = F.avg_pool2d(two["image_hr"], 2)
    assert not torch.equal(averaged, two["image"])
    assert psnr(averaged, two["image"]) > 30.0


# ---------------------------------------------------------------------------------------------------
# 7b. the forward pass no longer copies every Gaussian when nobody is going to read them


@needs_gpu
@pytest.mark.parametrize("u", [1, 2])
def test_the_statistics_are_the_numbers_the_copies_used_to_produce(u, monkeypatch):
    """Against the GaussianModel properties themselves, which is where they used to come from.

    `result.gaussians[0]` is still built by the old code when somebody asks for it, so this compares
    the new arithmetic with the old one on the same forward pass, to the last bit of the float.
    """
    model = build(u, monkeypatch, views=4)
    result = model(batch(u, views=4), create_visual=True)

    gaussian = result.gaussians[0]
    used = gaussian.get_opacity > 0.05
    assert result.gaussians_usage[0] == (used.sum() / used.numel()).item()
    assert result.gaussians_scale[0] == gaussian.get_scaling.mean().item()
    assert result.gaussians_opacity[0] == gaussian.get_opacity.mean().item()
    assert 0.0 <= result.gaussians_usage[0] <= 1.0
    assert result.gaussians_scale[0] > 0.0


@needs_gpu
def test_the_statistics_survive_without_the_gaussian_objects(monkeypatch):
    """They are what the training loop could log, and the training loop never builds the objects."""
    model = build(2, monkeypatch, views=4)
    data = batch(2, views=4)
    training = model(data)
    visual = model(data, create_visual=True)

    assert training.gaussians == [] and training.pixelalign_xyz is None
    assert len(visual.gaussians) == 1 and visual.pixelalign_xyz is not None
    for key in ("gaussians_usage", "gaussians_scale", "gaussians_opacity"):
        assert training[key] == visual[key], key


@needs_gpu
@pytest.mark.parametrize("mode", ["create_visual", "inference", "evaluation"])
def test_the_gaussian_objects_are_there_for_everybody_who_reads_them(mode, monkeypatch):
    """The viewer, scripts/infer.py and evaluate.py all read result.gaussians or pixelalign_xyz."""
    model = build(2, monkeypatch, views=4)
    if mode != "create_visual":
        model.config[mode] = True
    result = model(batch(2, views=4), create_visual=mode == "create_visual")

    assert len(result.gaussians) == 1
    assert result.pixelalign_xyz is not None
    assert result.pixelalign_xyz.shape[-2:] == (IMAGE * 2, IMAGE * 2)
    assert result.gaussians[0].get_xyz.shape[0] == result.pixelalign_xyz[0, 0, 0].numel() * (
        result.pixelalign_xyz.shape[1]
    )


# ---------------------------------------------------------------------------------------------------
# 7c. a torn frame read must not kill a training run
#
# A run of 9600 steps died after roughly 190 000 frames on one `OSError: broken data stream when
# reading image file` out of an archive that reads fine before and after. The data sits on a network
# file system, so a single read coming back short is a thing that happens; a twenty hour training
# run ending that way must not be.


def truncated_archive(tmp_path, broken=(1,), frames=6):
    """A zip of lcam_fish frames where the members in `broken` are cut off halfway.

    A truncated PNG is the closest reproduction of the failure available without a network file
    system: the zip member decompresses to a prefix of a real image, and PIL raises while decoding
    it, which is exactly where the run died. Unlike the real fault it is permanent, so it exercises
    the substitution rather than the retry; the retry is pinned separately below.
    """
    import zipfile

    from PIL import Image as PILImage

    archive = tmp_path / "Scene" / "Data_hard" / "image_lcam_fish.zip"
    archive.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive, "w") as zf:
        for index in range(frames):
            buffer = io.BytesIO()
            PILImage.fromarray(aug_tests.synthetic_fisheye(seed=index)).save(buffer, format="PNG")
            data = buffer.getvalue()
            if index in broken:
                data = data[: len(data) // 2]
            zf.writestr(f"Scene/Data_hard/P000/image_lcam_fish/{index:06d}_lcam_fish_image.png", data)
        poses = np.zeros((frames, 7), dtype=np.float64)
        poses[:, 0] = np.arange(frames)  # a different translation per frame, so a swap is visible
        poses[:, 6] = 1.0
        text = "\n".join(" ".join(f"{value!r}" for value in row) for row in poses)
        zf.writestr("Scene/Data_hard/P000/pose_lcam_fish.txt", text)
    return archive


def archive_dataset(archive, **kwargs):
    from training.tartanair_dataset import TartanAirDataset

    options = dict(
        image_size=32,
        patch_size=16,
        num_views=2,
        num_input_views=1,
        view_selector={"type": "uniform"},
        camera_name="lcam_fish",
        normalize_intrinsics=True,
    )
    options.update(kwargs)
    return TartanAirDataset(str(archive), **options)


def test_a_healthy_archive_still_reads_every_frame_it_was_asked_for(tmp_path):
    """The control: with nothing broken, no frame is substituted and nothing is reported."""
    data = archive_dataset(truncated_archive(tmp_path / "ok", broken=()))
    pyrandom.seed(3)
    sample = data[0]

    assert sample["index"][:, 0].tolist() == [0, 5], "uniform over six frames"
    assert data._read_problems == 0


@pytest.mark.parametrize("augmentation", [False, True])
def test_a_torn_frame_is_replaced_by_a_neighbour_with_its_own_pose(tmp_path, capsys, augmentation):
    """The frame that cannot be read is swapped for a neighbour, and the pose follows the picture.

    This is the property the whole guard stands on. A substituted frame is a different moment in
    the trajectory; pairing it with the pose of the frame that failed would be a silent geometry
    error, which is worse than the crash it replaces. The poses here carry the frame number in
    their translation, so the test can say which frame the pose belongs to.
    """
    archive = truncated_archive(tmp_path / f"aug{augmentation}", broken=(5,))
    data = archive_dataset(
        archive,
        camera_augmentation=augmentation,
        camera_aug_per_view_fraction=0.0,
    )
    pyrandom.seed(3)
    sample = data[0]

    frames = sample["index"][:, 0].tolist()
    assert frames[0] == 0, "the readable frame is untouched"
    assert frames[1] == 4, "frame 5 is unreadable, its nearest readable neighbour stands in"
    assert data._read_problems >= 1

    # the pose really is the substitute's, not the one that was asked for
    translations = sample["c2w"][:, :3, 3]
    assert translations[1].abs().sum().item() == pytest.approx(4.0)
    assert sample["image"].shape[0] == 2

    reported = capsys.readouterr().err
    assert "damaged read" in reported and "STANDS IN" in reported
    assert "frame 5" in reported and "P000" in reported


def test_a_transient_read_is_retried_with_a_fresh_archive_handle(tmp_path, capsys, monkeypatch):
    """The real fault is transient, so the retry has to read the bytes again, not decode them again.

    `_drop_zip` is what makes the retry a fresh read down to the file system; a retry that kept the
    cached handle would be the same bytes a second time, which cannot recover a short read. The
    frame asked for is the frame delivered, so nothing about the sample changes.
    """
    from training.tartanair_dataset import TartanAirDataset

    data = archive_dataset(truncated_archive(tmp_path / "flaky", broken=()))
    dropped = []
    original_drop = data._drop_zip
    monkeypatch.setattr(
        data, "_drop_zip", lambda path: (dropped.append(path), original_drop(path))[1]
    )

    calls = []
    original_decode = TartanAirDataset._decode_image

    def flaky(self, record, frame_idx):
        calls.append(frame_idx)
        if calls.count(frame_idx) == 1 and frame_idx == 5:
            raise OSError("broken data stream when reading image file")
        return original_decode(self, record, frame_idx)

    monkeypatch.setattr(TartanAirDataset, "_decode_image", flaky)

    pyrandom.seed(3)
    sample = data[0]

    assert sample["index"][:, 0].tolist() == [0, 5], "the retry got the frame that was asked for"
    assert calls.count(5) == 2, "one failure, one successful retry"
    assert dropped == [str(data.trajectories[0].archive_path)], "the handle was reopened in between"
    reported = capsys.readouterr().err
    assert "a retry of the same frame worked" in reported


def test_an_archive_that_is_broken_through_fails_loudly(tmp_path, capsys):
    """A real fault has to stay a failure. Quietly substituting for ever would hide a dead archive."""
    archive = truncated_archive(tmp_path / "dead", broken=tuple(range(6)))
    data = archive_dataset(archive, max_resample_tries=3)

    pyrandom.seed(3)
    with pytest.raises(RuntimeError, match="Could not sample"):
        data[0]

    reported = capsys.readouterr().err
    assert reported.count("giving up on this sample") == 3, "one per resample try"
    assert "stayed unreadable" in reported


def test_a_substitute_never_duplicates_a_frame_the_sample_already_has(tmp_path):
    """Two views of one frame would be two views with nothing between them to reconstruct from."""
    from training.tartanair_dataset import TartanAirDataset

    data = archive_dataset(truncated_archive(tmp_path / "dup", broken=()), num_views=3)
    record = data.trajectories[0]

    # frame 3 is wanted, 2 and 4 are already in the sample, so the search has to go further out
    candidates = data._candidate_frames(record, 3, avoid=[1, 2, 3, 4])
    assert candidates[0] == 3
    assert 2 not in candidates and 4 not in candidates
    assert 5 in candidates
    assert all(0 <= frame < len(record.frame_entries) for frame in candidates)

    # at the end of a trajectory the search cannot run off it
    assert all(f < len(record.frame_entries) for f in data._candidate_frames(record, 5, avoid=[]))
    assert all(f >= 0 for f in data._candidate_frames(record, 0, avoid=[]))
    assert isinstance(TartanAirDataset._candidate_frames(data, record, 0, []), list)


def test_the_error_list_stays_a_closed_list():
    """A bug in this file has to keep crashing the run instead of becoming a substituted frame."""
    from training import tartanair_dataset

    assert OSError in tartanair_dataset.READ_ERRORS
    assert Exception not in tartanair_dataset.READ_ERRORS
    assert not any(kind is BaseException for kind in tartanair_dataset.READ_ERRORS)
    for noisy in (KeyError, TypeError, AttributeError, IndexError, RuntimeError):
        assert not issubclass(noisy, tuple(tartanair_dataset.READ_ERRORS)), noisy


# ---------------------------------------------------------------------------------------------------
# 8. the learning rate of the new head, and the levers of the training script


def head_and_camera_model():
    """A stand in with the shape of the real head: a layer norm gain and two weight matrices."""
    model = torch.nn.Module()
    model.image_token_decoder = torch.nn.Sequential(
        torch.nn.LayerNorm(8, bias=False), torch.nn.Linear(8, 8, bias=False)
    )
    model.color_skip = torch.nn.Linear(3, 3, bias=False)
    model.alpha_head = torch.nn.Linear(8, 1)
    model.backbone = torch.nn.Linear(8, 8)
    return model


def test_the_gaussian_head_is_its_own_parameter_group():
    """Decoder and colour skip in the head groups, the camera heads still in theirs, rest untouched."""
    assert train.is_head_parameter("module.image_token_decoder.1.weight")
    assert train.is_head_parameter("color_skip.weight")
    assert not train.is_head_parameter("transformer_encoder.0.attn.qkv.weight")

    model = head_and_camera_model()
    optimizer = train.configure_optimizer(model, 0.05, 1e-4, (0.9, 0.95))
    groups = {group["name"]: {id(p) for p in group["params"]} for group in optimizer.param_groups}

    assert optimizer.param_groups[0]["name"] == "decay", "train/lr logs this group"
    assert groups["head_decay"] == {
        id(model.image_token_decoder[1].weight),
        id(model.color_skip.weight),
    }
    # the layer norm gain of the head is one dimensional, so it lands in the head's nodecay group
    assert groups["head_nodecay"] == {id(model.image_token_decoder[0].weight)}
    assert groups["camera_decay"] == {id(model.alpha_head.weight)}
    assert groups["camera_nodecay"] == {id(model.alpha_head.bias)}
    assert groups["decay"] == {id(model.backbone.weight)}
    assert groups["nodecay"] == {id(model.backbone.bias)}
    # the camera heads win over the head names, so an existing comparison keeps its partition
    assert not (groups["head_decay"] & groups["camera_decay"])


@pytest.mark.parametrize("scale", [1.0, 0.1, 5.0])
def test_head_lr_scale_only_moves_the_head_groups(scale):
    model = head_and_camera_model()
    optimizer = train.configure_optimizer(model, 0.05, 1e-3, (0.9, 0.95))
    scheduler = train.configure_lr_scheduler(
        optimizer, total_train_steps=100, warmup_steps=0, head_lr_scale=scale
    )
    scheduler.step()

    rates = {group["name"]: group["lr"] for group in optimizer.param_groups}
    for name, lr in rates.items():
        expected = rates["decay"] * (scale if name.startswith("head") else 1.0)
        assert lr == pytest.approx(expected), name


def test_head_lr_scale_of_one_is_the_schedule_everything_else_gets():
    """The default must not be a different number that happens to be close."""
    model = head_and_camera_model()
    optimizer = train.configure_optimizer(model, 0.05, 1e-3, (0.9, 0.95))
    scheduler = train.configure_lr_scheduler(optimizer, total_train_steps=50, warmup_steps=5)
    for _ in range(20):
        scheduler.step()
        rates = {group["name"]: group["lr"] for group in optimizer.param_groups}
        assert rates["head_decay"] == rates["decay"]
        assert rates["head_nodecay"] == rates["nodecay"]


def test_the_cluster_check_builds_two_configs_that_differ_in_one_thing():
    """scripts/hires_init_check.py compares the two arms, so its two configs may differ in one key.

    Checked here rather than by running it, because it needs a real checkpoint and a GPU. The run
    itself was done by hand on a tiny model and real frames before this was committed.
    """
    check = load_script("hires_init_check.py")
    namespace = edict(
        config=os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "config",
            "erayzer_train_tartanair.yaml",
        ),
        checkpoint="/nowhere/last.pt",
        data="/nowhere/data",
        batch_size=1,
        overrides=[("model.camera_model", "eucm")],
    )
    coarse = check.build_config(namespace, 1)
    fine = check.build_config(namespace, 3)

    assert coarse.model.gs_per_pixel_sqrt == 1 and fine.model.gs_per_pixel_sqrt == 3
    assert coarse.model.camera_model == fine.model.camera_model == "eucm"
    assert coarse.dataset.camera_augmentation is True, "only that path delivers image_hr"
    assert coarse.training.resume_ckpt == fine.training.resume_ckpt == "/nowhere/last.pt"
    assert float(fine.training.perceptual_loss_weight) == 0.0, "nothing here trains"


# ---------------------------------------------------------------------------------------------------
# 8b. the side by side pictures


def load_script(name):
    import importlib.util

    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    path = os.path.join(repo, "scripts", name)
    spec = importlib.util.spec_from_file_location(name[:-3], path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_comparison_upscales_without_smoothing():
    """A smooth upscaler would lend the coarse tiles edges they do not have, in a sharpness panel."""
    compare = load_script("hires_compare_images.py")
    small = torch.tensor([[[0.0, 1.0], [1.0, 0.0]]]).repeat(3, 1, 1)

    big = compare.upscale(small, 4)
    assert big.shape == (3, 4, 4)
    assert set(big.flatten().tolist()) == {0.0, 1.0}, "nearest neighbour keeps the two values"
    assert torch.equal(compare.upscale(small, 2), small), "already at size, untouched"


def test_the_detail_box_stays_inside_the_valid_region():
    """On a fisheye frame the centre is fine, but a crop may not hang over the black border."""
    compare = load_script("hires_compare_images.py")
    size, crop = 64, 16

    assert compare.detail_box(None, size, crop) == (24, 24), "centred without a mask"

    corner = torch.zeros(1, size, size)
    corner[:, 4:20, 4:20] = 1.0
    top, left = compare.detail_box(corner, size, crop)
    assert (top, left) == (4, 4)
    assert corner[0, top : top + crop, left : left + crop].min().item() == 1.0

    assert compare.detail_box(torch.zeros(1, size, size), size, crop) == (24, 24), "empty mask"


def test_the_comparison_builds_two_independent_configs(tmp_path):
    """One config per run, each with its own checkpoint, and neither carries a second weight path."""
    compare = load_script("hires_compare_images.py")
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    base = os.path.join(repo, "config", "erayzer_train_tartanair.yaml")
    args = edict(data="/nowhere/data", overrides=[("model.camera_model", "eucm")])

    old = compare.build_config(base, args, "/nowhere/old.pt")
    new = compare.build_config(base, args, "/nowhere/new.pt")
    assert old.evaluation["checkpoint_path"] == "/nowhere/old.pt"
    assert new.evaluation["checkpoint_path"] == "/nowhere/new.pt"
    assert str(old.training.resume_ckpt).lower() == "none", "the weights come from one place only"
    assert old.dataset.eval_path == "/nowhere/data"
    assert old.model.camera_model == "eucm", "the -s overrides reach both"
    assert float(old.training.perceptual_loss_weight) == 0.0, "nothing here trains"


def test_the_comparison_job_names_both_runs_and_their_own_configs():
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    script = open(os.path.join(repo, "slurm", "hires_compare.sh")).read()
    assert 'OLD_CONFIG="${OLD_CONFIG:-$OLD_DIR/config.yaml}"' in script
    assert 'NEW_CONFIG="${NEW_CONFIG:-$NEW_DIR/config.yaml}"' in script
    assert "scripts/hires_compare_images.py" in script

    evaluation = open(os.path.join(repo, "slurm", "hires_evaluate.sh")).read()
    assert "-s evaluation.checkpoint_path" in evaluation
    assert "-s training.resume_ckpt none" in evaluation
    # the fly through is off unless asked for, and asking is one variable
    assert '[[ -n "${RENDER_VIDEO:-}" ' in evaluation
    assert "-s evaluation.render_video true" in evaluation
    # and so is the input view scoring
    assert '[[ -n "${RENDER_INPUT_VIEWS:-}" ' in evaluation
    assert "-s model.render_input_views true" in evaluation
    # and both oracles
    assert "-s evaluation.oracle_camera true" in evaluation
    assert "-s evaluation.oracle_pose true" in evaluation
    assert "CAMERA_AUG=1" in evaluation, "the oracles need the path that knows the truth"
    # and the draw is pinned, so the arms of a comparison see the same data
    assert "-s evaluation.seed" in evaluation
    assert "data_fingerprint" in evaluation
    # the holdout is read as stored unless the caller says otherwise
    assert "-s dataset.camera_augmentation false" in evaluation
    assert 'CONFIG="${CONFIG:-config/erayzer_train_tartanair.yaml}"' in evaluation


@needs_gpu
def test_the_shift_sweep_runs_and_separates_the_tiling_from_the_resolution(monkeypatch, capsys):
    """The sweep has to run, and its control has to do the job it is there for.

    The control draws the PARENT Gaussians at the fine resolution and averages them down, with no
    tiling in it, so it separates the cost of the resolution change from the cost of tiling. At the
    sizes this project renders at it is well above the tiled rows, which is what says the gap is
    the tiling. It is deliberately NOT asserted to be a ceiling: with footprints far below a pixel
    it can be beaten, and the script says so.
    """
    sweep = load_script("tile_shift_sweep.py")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            # the "=" form, because argparse reads a leading minus as another option
            "tile_shift_sweep.py", "--size", "128", "--factor", "2",
            "--scale-shifts=-0.6931,-0.25", "--opacity-shifts=0.0",
        ],
    )
    sweep.main()

    printed = capsys.readouterr().out
    control = float(printed.split("averaged down: ")[1].split(" dB")[0])
    rows = [
        float(line.split()[2])
        for line in printed.splitlines()
        if line.strip().startswith("-0.")
    ]
    assert len(rows) == 2
    assert control > max(rows), "at 128 px the resolution change is cheap and the tiling is the gap"
    assert rows[1] > rows[0] + 2.0, "the scale shift is the knob that moves this measurement"
    assert "not a ceiling" in printed, "the control must not be read as an upper bound"
    assert "step 0 gap" in printed, "the caveat has to travel with the numbers"


def test_the_diagnosis_puts_every_slant_on_its_own_gaussian():
    """The ordering the slant diagnosis stands on, checked against the model's own rearrange.

    The Gaussians are laid out 'b (v hh ww ph pw) c', patch by patch and then pixel inside the
    patch, while a depth map is laid out row by row. A plain flatten would pair every slant value
    with the wrong Gaussian, and the diagnosis would still print a correlation, which is the one
    way it could look like an answer while being noise. So the inverse is tested against the
    forward that `ERayZer.forward` actually uses, not against itself.
    """
    from einops import rearrange

    diagnosis = load_script("hires_slant_diagnosis.py")
    b, v, hh, ww, ph, pw = 2, 3, 2, 3, 4, 4
    n = v * hh * ww * ph * pw
    per_gaussian = torch.arange(b * n, dtype=torch.float32).reshape(b, n, 1)

    # exactly the line of ERayZer.forward that lays the Gaussians out as an image
    image = rearrange(
        per_gaussian,
        "b (v hh ww ph pw) c -> b v c (hh ph) (ww pw)",
        v=v, hh=hh, ww=ww, ph=ph, pw=pw,
    )[:, :, 0]

    recovered = diagnosis.to_gaussian_order(image, ph, pw)
    assert torch.equal(recovered, per_gaussian.reshape(-1))

    # the negative control: the naive flatten really is different, so the test is not vacuous
    assert not torch.equal(image.reshape(-1), per_gaussian.reshape(-1))


def test_every_tool_runs_its_forward_pass_in_the_same_precision():
    """One autocast context, built in one place, for everything that reports a number.

    A second hand rolled one somewhere else would be a difference nobody finds later: the
    transformer would compute in another precision and the numbers would not be comparable, while
    everything still ran. It is also not optional, the attention of xformers has no float32 kernel
    on the cluster's cards and a forward pass outside it raises.
    """
    import evaluate

    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    # Every tool that runs a forward pass of the model, and all of them have to use the one
    # context. hires_init_check.py had none at all and would have died on the cluster the way the
    # slant diagnosis did, with an xformers kernel that has no float32 path.
    for name in (
        "evaluate.py",
        "scripts/hires_slant_diagnosis.py",
        "scripts/hires_compare_images.py",
        "scripts/hires_init_check.py",
    ):
        source = open(os.path.join(repo, name)).read()
        assert "autocast_context(" in source, name
        assert "model(batch" in source, f"{name} is supposed to run a forward pass"
        # nobody builds their own
        assert "torch.autocast(" not in source or name == "evaluate.py", name
    evaluation = open(os.path.join(repo, "evaluate.py")).read()
    assert evaluation.count("torch.autocast(") == 1, "only the one inside autocast_context"

    cpu = evaluate.autocast_context(edict({"training": {}}), torch.device("cpu"))
    assert cpu.__class__.__name__ == "nullcontext"
    for spelling, expected in (("bf16", torch.bfloat16), ("fp16", torch.float16)):
        context = evaluate.autocast_context(
            edict({"training": {"amp_dtype": spelling}}), torch.device("cuda")
        )
        assert context.fast_dtype == expected, spelling
    off = evaluate.autocast_context(
        edict({"training": {"use_amp": False}}), torch.device("cuda")
    )
    assert off._enabled is False


@needs_gpu
def test_the_slant_calibration_survives_the_autocast_of_the_real_path(monkeypatch):
    """The inversion the diagnosis stands on, recomputed inside the context it really runs in.

    The slant is rendered as a colour and read back with two calibration renders,
    (render(v) - render(0)) / (render(1) - render(0)). That division is by a small number wherever
    coverage is thin, so a reduced precision render anywhere in it would not fail, it would quietly
    return a wrong slant and the diagnosis would still print a correlation.

    A CONSTANT field is what makes this checkable: the rendering is an alpha weighted average of the
    per Gaussian values, so a constant c has to come back as exactly c at every covered pixel,
    whatever the coverage is. The renderer forces float32 on its inputs and 3DGEER turns autocast
    off around itself, so the claim is that the constant survives; this is the measurement of it.
    """
    diagnosis = load_script("hires_slant_diagnosis.py")
    import evaluate

    cfg = config(1, views=4, inputs=2)
    cfg.evaluation = edict({"checkpoint_path": "", "out_dir": ""})
    # float16 rather than bfloat16: the development card has no bf16, and the question here is
    # whether a reduced precision context leaks into the calibration at all, which fp16 asks just
    # as well. The cluster runs the same code with bf16.
    cfg.training.amp_dtype = "fp16"
    cfg.training.use_amp = True

    model = eucm_tests.build_model(cfg, monkeypatch)
    data = batch(1, views=4)
    with torch.no_grad(), evaluate.autocast_context(cfg, torch.device("cuda")):
        result = model(data)
    assert len(result.gaussians) == 1, "the diagnosis reads the Gaussian objects"

    n = result.gaussians[0].get_xyz.shape[0]
    ones = torch.ones(n, device="cuda")
    zero_render = diagnosis.render_with_colour(model, result, torch.zeros_like(ones), IMAGE, IMAGE)
    one_render = diagnosis.render_with_colour(model, result, ones, IMAGE, IMAGE)
    span = one_render - zero_render
    covered = span.abs() > 1e-3
    assert covered.float().mean().item() > 0.2, "a blank rendering would make this vacuous"

    for constant in (0.25, 1.0, 3.7, -0.5):
        drawn = diagnosis.render_with_colour(model, result, ones * constant, IMAGE, IMAGE)
        recovered = ((drawn - zero_render) / span)[covered]
        assert recovered.dtype == torch.float32, "the calibration must not be done in half precision"
        error = (recovered - constant).abs().max().item()
        assert error < 1e-3, f"constant {constant} came back off by {error:.2e}"

    # the negative control: a field that is not constant must not come back constant, or the
    # inversion would be returning a number that carries no slant at all
    varying = torch.linspace(0.0, 4.0, n, device="cuda")
    drawn = diagnosis.render_with_colour(model, result, varying, IMAGE, IMAGE)
    recovered = ((drawn - zero_render) / span)[covered]
    assert recovered.std().item() > 0.05, "the inversion has to carry the variation of the field"


def test_the_training_script_carries_both_levers():
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    script = open(os.path.join(repo, "slurm", "train_tartanair.sh")).read()
    assert '[[ -n "${GS_PER_PIXEL_SQRT:-}" ]]' in script
    assert "-s model.gs_per_pixel_sqrt" in script
    assert '[[ -n "${HEAD_LR_SCALE:-}" ]]' in script
    assert "-s training.head_lr_scale" in script


def test_the_config_hands_the_factor_to_the_loader(tiny_root):
    """build_dataset reads it off model.gs_per_pixel_sqrt, which is where the model reads it."""
    from training.datasets import build_dataset

    cfg = edict(
        {
            "dataset": {
                "name": "tartanair",
                "train_path": tiny_root,
                "camera_name": "lcam_fish",
                "camera_augmentation": True,
                "camera_aug_per_view_fraction": 0.0,
            },
            "model": {
                "image_tokenizer": {"image_size": 32, "patch_size": 16},
                "gs_per_pixel_sqrt": 2,
            },
            "training": {
                "num_views": 2,
                "num_input_views": 1,
                "view_selector": {"type": "uniform"},
            },
        }
    )
    assert build_dataset(cfg, split="train").gs_per_pixel_sqrt == 2
    cfg.model.gs_per_pixel_sqrt = 1
    assert build_dataset(cfg, split="train").gs_per_pixel_sqrt == 1
