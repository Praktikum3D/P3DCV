"""One camera per view: the (E)UCM alpha and beta, the loader that varies them, and the logging.

`fx, fy, cx, cy` have always been predicted from the camera token of each view, so the intrinsics
were per view long before this change. Only alpha and beta were built from the mean of the view
tokens and broadcast over the scene. They now keep that scene value and add a deviation per view,
from a head whose weight and bias start at zero, so

* the forward pass starts out bitwise identical to the one camera per scene model,
* the deviation receives gradient and can pull two views apart,
* the loader produces scenes whose views really do have different cameras, for a configurable share
  of its samples, and reproduces the old loader exactly while that share is zero.

The bit identity against the previous revision of the code itself was checked once, outside pytest,
by capturing a forward pass and three loader samples before the change and comparing them after with
`torch.equal`. What stays here is the equivalent comparison between the two arms of the switch
`model.camera_per_view`, whose off branch is literally the old expression, plus the negative control
for each claim, because an equality test that cannot fail proves nothing.

Run from the repository root:
    pytest tests/test_camera_per_view.py
"""

import math
import os
import random
import sys
import tempfile

import numpy as np
import pytest
import torch
from easydict import EasyDict as edict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

cv2 = pytest.importorskip("cv2")

import train
import test_camera_aug as aug_tests
import test_eucm_base as eucm_tests
from erayzer_core.model.utils_gaussian import camera_theta
from training.camera_augmentation import (
    DEFAULT_PER_VIEW_FRACTION,
    FISH_SIZE,
    MODEL_CODES,
    remap_views,
    sample_camera,
)
from training.tartanair_dataset import TartanAirDataset

needs_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="the renderer needs a GPU")

OUTPUTS = ("fxfycxcy", "render", "ray_o", "c2w", "fxfycxcy_input", "fxfycxcy_target")


# ---------------------------------------------------------------------------------------------------
# 1. the model: zero deviation changes nothing, and the deviation is real


def build(camera_model, monkeypatch, **model):
    return eucm_tests.build_model(eucm_tests.model_config(camera_model, **model), monkeypatch)


def forward(model, seed=1):
    torch.manual_seed(seed)
    return model(eucm_tests.sample_batch())


def same_weights(source, target):
    """Copy every parameter and buffer across, so only the switch can explain a difference."""
    missing, unexpected = target.load_state_dict(source.state_dict(), strict=True)
    assert not missing and not unexpected


@needs_gpu
@pytest.mark.parametrize("camera_model", ["ucm", "eucm"])
def test_the_zero_deviation_forward_is_bitwise_the_one_camera_per_scene_one(camera_model, monkeypatch):
    """Switch on against switch off, same weights: every output equal to the bit.

    The off branch of `camera_parameter_per_view` is the expression the model used while alpha was a
    scene value, so this is the guarantee that resuming a checkpoint into the new model starts the
    run exactly where the old one left off.
    """
    per_view = build(camera_model, monkeypatch, camera_per_view=True)
    per_scene = build(camera_model, monkeypatch, camera_per_view=False)
    same_weights(per_view, per_scene)
    assert per_view.camera_per_view is True and per_scene.camera_per_view is False

    got, want = forward(per_view), forward(per_scene)
    assert want.render.std().item() > 1e-4, "a blank rendering would make this vacuous"
    for key in OUTPUTS:
        assert torch.equal(got[key], want[key]), f"{key} moved although the deviation is zero"


@needs_gpu
def test_the_control_a_deviation_that_is_not_zero_does_move_the_forward_pass(monkeypatch):
    """The negative control of the test above: the comparison is able to fail."""
    per_view = build("ucm", monkeypatch, camera_per_view=True)
    per_scene = build("ucm", monkeypatch, camera_per_view=False)
    same_weights(per_view, per_scene)

    with torch.no_grad():
        per_view.alpha_head_view.bias.fill_(0.5)
    got, want = forward(per_view), forward(per_scene)
    assert not torch.equal(got.fxfycxcy[:, 4], want.fxfycxcy[:, 4]), "alpha did not react"
    assert not torch.equal(got.render, want.render), "the rendering did not react"


@needs_gpu
def test_a_deviation_per_view_really_differs_between_views(monkeypatch):
    """A non zero weight makes alpha differ from view to view, which is the whole point."""
    model = build("ucm", monkeypatch, camera_per_view=True)
    with torch.no_grad():
        model.alpha_head_view.weight.normal_(0.0, 1.0)
    alpha = forward(model).fxfycxcy[:, 4]
    assert alpha.std().item() > 1e-4, f"the views all got the same alpha: {alpha}"
    assert ((alpha > 0.0) & (alpha < 1.0)).all(), "the sigmoid still has to bound alpha"


@needs_gpu
@pytest.mark.parametrize("camera_model,tail", [("ucm", ["alpha_head_view"]),
                                               ("eucm", ["alpha_head_view", "beta_head_view"])])
def test_the_per_view_heads_are_the_last_modules_built(camera_model, tail, monkeypatch):
    """Where in `__init__` they are created decides the weights of every module built after them.

    `nn.Linear` draws from the global generator. Putting these heads next to `alpha_head`, where
    they belong by subject, shifts the random initialisation of the whole encoder, decoder and
    upsampler, so a run from scratch with a fixed seed quietly gets different weights everywhere.
    Nothing else in the suite notices that, because every test either loads weights or only compares
    one model against another built the same way. This is the pin, and it is why the construction
    sits at the end of `__init__` with a comment saying so.
    """
    model = build(camera_model, monkeypatch, camera_per_view=True)
    names = [name for name, _ in model.named_parameters()]
    expected = [f"{head}.{part}" for head in tail for part in ("weight", "bias")]
    assert names[-len(expected):] == expected, "a parameter is created after the per view heads"
    modules = [name for name, _ in model.named_modules() if name]
    assert modules[-len(tail):] == tail, "a module is created after the per view heads"


@needs_gpu
@pytest.mark.parametrize("camera_per_view", [True, False])
def test_the_parameter_set_does_not_depend_on_the_switch(camera_per_view, monkeypatch):
    """Both arms carry the same keys, so one checkpoint serves the comparison run and the real run."""
    model = build("eucm", monkeypatch, camera_per_view=camera_per_view)
    keys = set(model.state_dict())
    assert {"alpha_head.weight", "alpha_head_view.weight", "beta_head_view.bias"} <= keys


def test_the_default_is_a_camera_per_view(monkeypatch):
    """The value a config that does not mention the switch gets, built on the CPU so it always runs.

    Nothing else pins it. Every other test in this file sets the switch explicitly, so flipping the
    default in `ERayZer.__init__` to False leaves the whole suite green while every training run
    that does not pass `-s model.camera_per_view` silently becomes the other arm of the comparison.
    The test above is the reason this one can be cheap: the parameter set does not depend on the
    switch, so constructing the model is enough and no forward pass is needed.
    """
    config = eucm_tests.model_config("ucm")
    assert "camera_per_view" not in config.model, "the config has to be silent about it"
    model = eucm_tests.build_model(config, monkeypatch, device="cpu")
    assert model.camera_per_view is True


# ---------------------------------------------------------------------------------------------------
# 1b. the switch says what the weights MEAN, so loading has to check it
#
# `test_the_parameter_set_does_not_depend_on_the_switch` is what makes a checkpoint portable between
# the two arms, and it is also what makes the mistake invisible: `load_state_dict(strict=False)`
# reports neither a missing nor an unexpected key when a per view checkpoint is loaded into a model
# built with the switch off, so the run finishes and writes a table of numbers for a different
# model. Measured once on a real per view run, the predicted alpha read 0.3359 instead of 0.6200
# with `missing=[]` and `unexpected=[]`. `train.save_checkpoint` has always stored the training
# config under "config"; `evaluate.check_checkpoint_config` is what finally reads it.


def checkpoint_file(tmpdir, config=None, name="ckpt.pt"):
    """A checkpoint of the shape `train.save_checkpoint` writes, with no weights in it."""
    path = os.path.join(tmpdir, name)
    payload = {"model": {}}
    if config is not None:
        payload["config"] = config
    torch.save(payload, path)
    return path


def loading_config(checkpoint_path, **model):
    """A config `evaluate.build_model` can build, whose model class is a torch Identity.

    The guard runs before a single weight is copied and has nothing to do with the architecture, so
    the smallest model that survives `model_cls(config).to(device)` is the honest one to use here:
    anything larger would be testing xformers rather than the check.
    """
    return edict({
        "model": dict({"class_name": "torch.nn.Identity"}, **model),
        "evaluation": {"checkpoint_path": checkpoint_path},
    })


def build_with(config):
    import evaluate

    return evaluate.build_model(config, torch.device("cpu"), rank=0)


def test_a_checkpoint_trained_per_view_is_refused_by_a_model_built_per_scene():
    """The silent failure, turned into a stop.

    Both directions, because the mistake is symmetric: the comparison arm of a sieve is built with
    the switch off and would load a per view checkpoint just as happily as the other way round.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        trained_per_view = checkpoint_file(tmpdir, {"model": {"camera_per_view": True}}, "a.pt")
        trained_per_scene = checkpoint_file(tmpdir, {"model": {"camera_per_view": False}}, "b.pt")

        with pytest.raises(ValueError, match="trained with model.camera_per_view true"):
            build_with(loading_config(trained_per_view, camera_per_view=False))
        with pytest.raises(ValueError, match="trained with model.camera_per_view false"):
            build_with(loading_config(trained_per_scene, camera_per_view=True))

        # And the message has to say what to do about it, or it is only a different kind of dead end.
        with pytest.raises(ValueError, match=r"-s model.camera_per_view true"):
            build_with(loading_config(trained_per_view, camera_per_view=False))


def test_a_matching_pair_loads_and_so_does_a_checkpoint_that_predates_the_switch():
    """The guard must not refuse anything that is actually fine, in all three shapes it comes in.

    An old checkpoint says nothing about a switch it never had, and the released `erayzer_multi.pt`
    carries no config at all. Neither is a disagreement, and turning either into an error would stop
    every evaluation this project runs on them.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        matching = checkpoint_file(tmpdir, {"model": {"camera_per_view": True}}, "a.pt")
        assert build_with(loading_config(matching, camera_per_view=True)) is not None

        older = checkpoint_file(tmpdir, {"model": {"camera_model": "ucm"}}, "b.pt")
        assert build_with(loading_config(older, camera_per_view=False)) is not None

        configless = checkpoint_file(tmpdir, None, "c.pt")
        assert build_with(loading_config(configless, camera_per_view=False)) is not None


def test_the_guard_compares_the_effective_setting_and_not_the_presence_of_a_key():
    """A config that leaves the switch out means the model's default, on the loading side too.

    The common case by far: a checkpoint trained with the default and a config file that never
    mentions the switch. Comparing keys instead of values would either refuse that pair or wave
    through the one below it.
    """
    import evaluate

    assert evaluate.GUARDED_MODEL_KEYS["camera_per_view"] is True, (
        "the guard's default has to be the one ERayZer.__init__ applies"
    )
    with tempfile.TemporaryDirectory() as tmpdir:
        per_view = checkpoint_file(tmpdir, {"model": {"camera_per_view": True}}, "a.pt")
        per_scene = checkpoint_file(tmpdir, {"model": {"camera_per_view": False}}, "b.pt")

        assert build_with(loading_config(per_view)) is not None, "silence means the default, True"
        with pytest.raises(ValueError, match="trained with model.camera_per_view false"):
            build_with(loading_config(per_scene))


# ---------------------------------------------------------------------------------------------------
# 2. the gradient reaches the deviation head, and it can separate two views


@needs_gpu
def test_the_deviation_head_receives_gradient(monkeypatch):
    """Gradient of the predicted alpha with respect to the per view head, weight and bias."""
    model = build("ucm", monkeypatch, camera_per_view=True)
    result = forward(model)
    # A weight per view, all positive: a symmetric weighting would cancel the bias gradient of both
    # heads exactly, since every view starts with the same alpha and so with the same derivative.
    weights = torch.linspace(0.2, 1.0, result.fxfycxcy.shape[0], device=result.fxfycxcy.device)
    (result.fxfycxcy[:, 4] * weights).sum().backward()

    assert model.alpha_head_view.weight.grad.abs().sum().item() > 0, "no gradient on the weight"
    assert model.alpha_head_view.bias.grad.abs().sum().item() > 0, "no gradient on the bias"
    assert model.alpha_head.weight.grad.abs().sum().item() > 0, "the scene part still has to learn"


@needs_gpu
def test_the_control_the_switch_off_leaves_the_deviation_head_without_gradient(monkeypatch):
    """The negative control: with the switch off the head is not in the graph at all."""
    model = build("ucm", monkeypatch, camera_per_view=False)
    result = forward(model)
    # A weight per view, all positive: a symmetric weighting would cancel the bias gradient of both
    # heads exactly, since every view starts with the same alpha and so with the same derivative.
    weights = torch.linspace(0.2, 1.0, result.fxfycxcy.shape[0], device=result.fxfycxcy.device)
    (result.fxfycxcy[:, 4] * weights).sum().backward()

    for name in ("weight", "bias"):
        grad = getattr(model.alpha_head_view, name).grad
        assert grad is None or torch.equal(grad, torch.zeros_like(grad)), name
    assert model.alpha_head.weight.grad.abs().sum().item() > 0, "the scene part still has to learn"


def separation_run(model, targets, steps=60, lr=0.2):
    """Ask the model for a different alpha in each view and report how far the views move apart.

    Supervised on the predicted alpha on purpose: this measures whether the head *can* separate the
    views, not whether the rendering loss wants it to. The gradient still travels the full forward
    path, from the camera token of each view through the scene mean and the deviation head.
    """
    device = next(model.parameters()).device
    want = torch.tensor(targets, device=device)
    optimizer = torch.optim.Adam(
        [p for n, p in model.named_parameters() if "alpha_head" in n], lr=lr
    )
    first = last = None
    for step in range(steps):
        optimizer.zero_grad(set_to_none=True)
        alpha = forward(model).fxfycxcy[: len(targets), 4]
        loss = (alpha - want).square().mean()
        loss.backward()
        optimizer.step()
        if step == 0:
            first = (alpha.detach().clone(), loss.item())
        last = (alpha.detach().clone(), loss.item())
    return first, last


@needs_gpu
def test_the_head_separates_two_views_whose_cameras_differ(monkeypatch):
    """Two views, two different true alphas: the per view head follows both, the scene head cannot.

    The same run with `model.camera_per_view` off is the negative control, and it is the interesting
    half: there alpha is one number for the scene, so the two views can only meet in the middle and
    the error floor is the half distance between the targets.
    """
    targets = [0.30, 0.85]
    per_view = build("ucm", monkeypatch, camera_per_view=True)
    per_scene = build("ucm", monkeypatch, camera_per_view=False)
    same_weights(per_view, per_scene)

    (start_alpha, start_loss), (end_alpha, end_loss) = separation_run(per_view, targets)
    assert start_alpha[0].item() == pytest.approx(start_alpha[1].item(), abs=1e-6), \
        "the views have to start out with the same alpha"
    assert abs(end_alpha[0] - end_alpha[1]).item() > 0.3, f"the views stayed together: {end_alpha}"
    for view, target in enumerate(targets):
        assert end_alpha[view].item() == pytest.approx(target, abs=0.1), f"view {view}: {end_alpha}"
    assert end_loss < 0.01 * start_loss

    (_, control_start), (control_end_alpha, control_end_loss) = separation_run(per_scene, targets)
    assert control_end_alpha[0].item() == pytest.approx(control_end_alpha[1].item(), abs=1e-6), \
        "one camera per scene cannot give two views two different alphas"
    # the best a single number can do is the midpoint, which leaves half the distance as error
    floor = ((0.5 * (targets[1] - targets[0])) ** 2)
    assert control_end_loss > 0.5 * floor
    assert control_end_loss > 20.0 * end_loss


@needs_gpu
def test_a_pinned_beta_still_reaches_no_head(monkeypatch):
    """learn_beta off keeps beta at exactly 1.0 per view and both beta heads out of the graph."""
    model = build("eucm", monkeypatch, camera_per_view=True)
    with torch.no_grad():  # even a head that is not zero any more must not move a pinned beta
        model.beta_head_view.weight.normal_(0.0, 1.0)
        model.beta_head_view.bias.fill_(0.7)
    result = forward(model)
    beta = result.fxfycxcy[:, 5]
    assert torch.equal(beta, torch.ones_like(beta))

    (result.render.square().mean() + result.fxfycxcy.sum()).backward()
    for head in (model.beta_head, model.beta_head_view):
        for name in ("weight", "bias"):
            grad = getattr(head, name).grad
            assert grad is None or torch.equal(grad, torch.zeros_like(grad)), name


@needs_gpu
def test_a_learnable_beta_varies_per_view(monkeypatch):
    """With learn_beta on, beta is per view too, positive, and its head gets gradient."""
    model = build("eucm", monkeypatch, camera_per_view=True, learn_beta=True)
    with torch.no_grad():
        model.beta_head_view.weight.normal_(0.0, 0.5)
    result = forward(model)
    beta = result.fxfycxcy[:, 5]
    assert (beta > 0).all() and torch.isfinite(beta).all()
    assert beta.std().item() > 1e-5, f"beta is the same in every view: {beta}"

    weights = torch.linspace(-1.0, 1.0, beta.shape[0], device=beta.device)
    (beta * weights).sum().backward()
    assert model.beta_head_view.weight.grad.abs().sum().item() > 0


# ---------------------------------------------------------------------------------------------------
# 2b. the rendering really uses the alpha of the view it renders


def wide_model(monkeypatch, views=10, inputs=5):
    """A model with several target views, built without the padding up to ten views.

    `forward` pads any sample of fewer than ten views by repeating the last one, and a padded view
    carries no camera of its own. Ten real views avoid that, and five of them are targets, so a
    collapse of the target cameras onto one view has somewhere to show.
    """
    config = eucm_tests.model_config("ucm", camera_per_view=True)
    config.training.num_views = views
    config.training.num_input_views = inputs
    config.training.num_target_views = views - inputs
    model = eucm_tests.build_model(config, monkeypatch)
    with torch.no_grad():  # a deviation that actually differs between the views
        model.alpha_head_view.weight.normal_(0.0, 0.5)
    return model


def alpha_sensitivity(model, views=10, seed=1, mutate=None):
    """How strongly each rendered target view reacts to the alpha of each view.

    A zero tensor is added to the per view alpha and differentiated against, which leaves every
    number in the forward pass untouched and still gives one handle per view. Returns the matrix of
    absolute gradients, one row per rendered target view, plus the view indices behind the rows.

    `mutate` runs on the per view alpha after the probe, so a negative control can break the path
    downstream of the handle rather than beside it.
    """
    device = next(model.parameters()).device
    probe = torch.zeros(1, views, 1, device=device, requires_grad=True)
    original = model.camera_parameter_per_view

    def patched(*args):
        out = original(*args) + probe
        return out if mutate is None else mutate(out)

    model.camera_parameter_per_view = patched

    generator = torch.Generator().manual_seed(seed)
    images = torch.rand(1, views, 3, 16, 16, generator=generator).to(device)
    torch.manual_seed(seed)
    result = model({"image": images})

    rows = []
    for slot in range(result.render.shape[1]):
        grad = torch.autograd.grad(result.render[0, slot].square().sum(), probe, retain_graph=True)[0]
        rows.append(grad[0, :, 0].abs().cpu())
    return torch.stack(rows), result.input_idx[0].tolist(), result.target_idx[0].tolist()


@needs_gpu
def test_the_rendering_uses_the_alpha_of_the_view_it_renders(monkeypatch):
    """Not that the head can produce two numbers, but that the renderer uses the right one.

    The alpha of a target view may only reach that view's own image. It travels there through
    `fxfycxcy_target` and the rays built from it; the input views reach every rendered image,
    because their alpha shapes the Gaussians of the whole scene. Replacing the per view alpha by the
    one of view 0 anywhere in `forward` breaks the diagonal below and leaves the suite otherwise
    untouched, which is what this test exists for.
    """
    model = wide_model(monkeypatch)
    sensitivity, input_idx, target_idx = alpha_sensitivity(model)
    assert len(target_idx) >= 2, "one target view cannot show a collapse of the target cameras"

    scale = sensitivity.max().item()
    assert scale > 0, "no rendered view reacts to any alpha at all"
    for slot, view in enumerate(target_idx):
        own = sensitivity[slot, view].item()
        assert own > 1e-6 * scale, f"rendered view {view} ignores its own alpha"
        for other_slot, other in enumerate(target_idx):
            if other_slot == slot:
                continue
            assert sensitivity[slot, other].item() == 0.0, \
                f"rendered view {view} reacts to the alpha of target view {other}"
        # the input views shape the scene, so they are allowed to reach every rendered image
        assert any(sensitivity[slot, view_in].item() > 0 for view_in in input_idx), \
            "the input cameras do not reach the rendering at all, the probe cannot be working"


@needs_gpu
def test_the_control_one_alpha_for_every_view_breaks_the_diagonal(monkeypatch):
    """The negative control: pin every view to the alpha of view 0 and the test above must fail.

    This is the mutation in one line. Giving every view the alpha of view 0 downstream of the head
    is what a careless rewrite of the gathers in `forward` would amount to, and the sensitivity of a
    rendered target view to its own alpha has to fall to zero for it.
    """
    model = wide_model(monkeypatch)
    collapse = lambda alpha: alpha[:, :1].expand(-1, alpha.shape[1], -1)

    sensitivity, _, target_idx = alpha_sensitivity(model, mutate=collapse)
    collapsed = [view for slot, view in enumerate(target_idx) if sensitivity[slot, view].item() == 0.0]
    assert collapsed, "the mutation did not change which alpha reaches which rendered view"


# ---------------------------------------------------------------------------------------------------
# 3. the loader


@pytest.fixture(scope="module")
def tiny_root():
    with tempfile.TemporaryDirectory() as tmp:
        aug_tests.write_trajectory(tmp, [aug_tests.synthetic_fisheye(seed=i) for i in range(3)])
        yield tmp


def loader(root, **kwargs):
    options = dict(camera_augmentation=True)
    options.update(kwargs)
    return aug_tests.build_dataset(root, **options)


def reference_augmented_sample(record_frames, image_size, supersample, mix, seed):
    """`_augmented_views` as it was before per view cameras, reproduced independently.

    Written out here rather than imported, so the promise that a fraction of zero is the old loader
    is pinned against a second implementation and does not need a git checkout, which does not work
    inside the development container.
    """
    random.seed(seed)
    rng = np.random.default_rng(random.getrandbits(63))
    camera = sample_camera(rng, mix)
    images, data_mask, intr_px, alpha_true = remap_views(
        record_frames, camera, image_size, supersample
    )
    intr = intr_px / image_size
    return {
        "image": images,
        "fxfycxcy": intr[None].expand(len(record_frames), -1).contiguous(),
        "data_mask": data_mask,
        "aug_fov_true": torch.tensor(float(camera.fov_deg), dtype=torch.float32),
        "aug_alpha_true": torch.tensor(float(alpha_true), dtype=torch.float32),
        "aug_model": torch.tensor(camera.code, dtype=torch.long),
    }


def frames_of(root):
    """The two frames the uniform view selector picks out of the three the fixture writes."""
    paths = sorted(
        os.path.join(folder, name)
        for folder, _, names in os.walk(root)
        for name in names
        if name.endswith(".png")
    )
    from PIL import Image

    return [np.asarray(Image.open(paths[i]).convert("RGB"), dtype=np.uint8) for i in (0, 2)]


def test_fraction_zero_is_bit_for_bit_the_loader_without_per_view_cameras(tiny_root):
    """Images, intrinsics, mask and all three true fields, including their scalar shape."""
    data = loader(tiny_root, camera_aug_per_view_fraction=0.0)
    for seed in (11, 99, 7):
        random.seed(seed)
        got = data[0]
        want = reference_augmented_sample(
            frames_of(tiny_root), 32, data.camera_aug_supersample, data.camera_aug_mix, seed
        )
        for key, value in want.items():
            assert got[key].shape == value.shape, f"{key}: shape {got[key].shape} vs {value.shape}"
            assert torch.equal(got[key], value), f"{key} changed at a fraction of zero"
        # the shape of the true fields is part of the promise: a scalar per sample, as before
        for key in ("aug_fov_true", "aug_alpha_true", "aug_model"):
            assert got[key].dim() == 0, f"{key} must stay a scalar while the fraction is zero"


def test_the_control_a_positive_fraction_does_change_the_loader(tiny_root):
    """The negative control: with every sample per view, nothing above still holds."""
    data = loader(tiny_root, camera_aug_per_view_fraction=1.0)
    random.seed(11)
    got = data[0]
    want = reference_augmented_sample(
        frames_of(tiny_root), 32, data.camera_aug_supersample, data.camera_aug_mix, 11
    )
    assert not torch.equal(got["image"], want["image"])
    assert got["aug_fov_true"].dim() == 1, "a positive fraction reports one value per view"


def test_fraction_one_gives_every_view_its_own_camera(tiny_root):
    data = loader(tiny_root, camera_aug_per_view_fraction=1.0)
    random.seed(3)
    sample = data[0]

    assert sample["image"].shape == (2, 3, 32, 32)
    assert sample["data_mask"].shape == (2, 1, 32, 32)
    assert sample["fxfycxcy"].shape == (2, 4)
    assert sample["aug_fov_true"].shape == (2,)
    assert sample["aug_alpha_true"].shape == (2,)
    assert sample["aug_model"].shape == (2,)
    assert not torch.equal(sample["fxfycxcy"][0], sample["fxfycxcy"][1]), "both views share a camera"
    assert sample["aug_fov_true"][0].item() != sample["aug_fov_true"][1].item()
    # the principal point stays in the middle of the image whatever camera was drawn
    assert sample["fxfycxcy"][:, 2].tolist() == pytest.approx([0.5, 0.5])
    for view in range(2):
        assert 60.0 <= sample["aug_fov_true"][view].item() <= 195.0
        assert 0.0 <= sample["aug_alpha_true"][view].item() <= 1.0
        assert int(sample["aug_model"][view].item()) in set(MODEL_CODES.values())


def test_a_shared_camera_sample_still_reports_one_value_per_view(tiny_root):
    """The samples that did not get per view cameras repeat their one camera, see `_aug_truth`."""
    data = loader(tiny_root, camera_aug_per_view_fraction=1e-9)  # positive, but never drawn
    random.seed(5)
    sample = data[0]
    assert sample["aug_fov_true"].shape == (2,)
    assert sample["aug_fov_true"][0].item() == sample["aug_fov_true"][1].item()
    assert torch.equal(sample["fxfycxcy"][0], sample["fxfycxcy"][1])
    assert torch.equal(sample["data_mask"][0], sample["data_mask"][1])


def share_per_view(data, draws, seed=17):
    """Share of samples whose two views ended up with different cameras."""
    random.seed(seed)
    different = 0
    for _ in range(draws):
        sample = data[0]
        different += int(sample["aug_fov_true"][0].item() != sample["aug_fov_true"][1].item())
    return different / draws


def test_the_fraction_is_the_share_of_samples_that_get_per_view_cameras(tiny_root):
    """Counted, not assumed: a third of the samples, give or take the noise of 150 draws."""
    assert share_per_view(loader(tiny_root, camera_aug_per_view_fraction=1.0), 20) == 1.0
    share = share_per_view(loader(tiny_root, camera_aug_per_view_fraction=1.0 / 3.0), 150)
    assert 0.22 < share < 0.45, f"a third of the samples should be per view, got {share}"


def test_an_impossible_fraction_is_refused(tiny_root):
    for bad in (-0.1, 1.5):
        with pytest.raises(ValueError, match="camera_aug_per_view_fraction"):
            loader(tiny_root, camera_aug_per_view_fraction=bad)


def test_a_mixed_batch_collates(tiny_root):
    """The reason both shapes cannot live in one batch: default_collate stacks them.

    Half the samples per view, half shared, and the true fields still stack, because the loader
    decides their shape once for the run and not per sample.
    """
    from torch.utils.data import DataLoader

    data = loader(tiny_root, camera_aug_per_view_fraction=0.5, data_repeat=8)
    random.seed(23)
    batch = next(iter(DataLoader(data, batch_size=4)))
    assert batch["image"].shape == (4, 2, 3, 32, 32)
    assert batch["data_mask"].shape == (4, 2, 1, 32, 32)
    for key in ("aug_fov_true", "aug_alpha_true", "aug_model"):
        assert batch[key].shape == (4, 2), key


def test_the_default_fraction_is_one_third(tiny_root):
    """A third per view, two thirds as before, which is the mixture the plan asks for."""
    assert DEFAULT_PER_VIEW_FRACTION == pytest.approx(1.0 / 3.0)
    data = TartanAirDataset(
        tiny_root, image_size=32, patch_size=16, num_views=2, num_input_views=1,
        view_selector={"type": "uniform"}, camera_name="lcam_fish", camera_augmentation=True,
    )
    assert data.camera_aug_per_view_fraction == pytest.approx(DEFAULT_PER_VIEW_FRACTION)


def test_the_config_can_set_the_fraction(tiny_root):
    """A plain float in the config reaches the dataset, which is what a sieve varies.

    Scalar on purpose: `sbatch --export` cannot carry a comma and `-s` cannot carry a dict, so a new
    config value has to survive as a single number.
    """
    from training.datasets import build_dataset as build_from_config

    config = edict({
        "dataset": {"name": "tartanair", "train_path": tiny_root, "camera_name": "lcam_fish",
                    "camera_augmentation": True},
        "model": {"image_tokenizer": {"image_size": 32, "patch_size": 16}},
        "training": {"num_views": 2, "num_input_views": 1,
                     "view_selector": {"type": "uniform"}},
        "data_repeat": 1,
    })
    assert build_from_config(config, split="train").camera_aug_per_view_fraction == \
        pytest.approx(DEFAULT_PER_VIEW_FRACTION)

    config.dataset.camera_aug_per_view_fraction = 0.75
    assert build_from_config(config, split="train").camera_aug_per_view_fraction == 0.75


def test_the_training_script_passes_both_knobs_as_plain_scalars():
    """A sieve varies them through sbatch --export, which cannot carry a comma or a dict."""
    script = open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                               "slurm", "train_tartanair.sh")).read()
    assert '-s dataset.camera_aug_per_view_fraction "$PER_VIEW_FRACTION"' in script
    assert '-s model.camera_per_view "$CAMERA_PER_VIEW"' in script
    assert '[[ -n "${PER_VIEW_FRACTION:-}" ]]' in script
    assert '[[ -n "${CAMERA_PER_VIEW:-}" ]]' in script
    # both have to survive the config parser as the scalars they are
    assert train._parse_value("0.3333") == pytest.approx(1.0 / 3.0, abs=1e-4)
    assert train._parse_value("0") == 0
    assert train._parse_value("false") is False


# ---------------------------------------------------------------------------------------------------
# 3b. the line detection, which used to assume the views of a sample share one camera


HORIZONTAL_CHAIN = np.array([[[480.0, 500.0], [500.0, 500.0], [520.0, 500.0]]], dtype=np.float32)
"""One chain in SOURCE pixels, short and near the centre, so every drawn camera still images it."""


def line_loader(root, **kwargs):
    """A loader that detects lines, with the detection on the source frame replaced by one chain.

    The detector itself is not what is under test here; which CAMERA each view's chain is mapped
    with is. Pinning the chain makes the two views differ in exactly one thing, their camera.
    """
    data = loader(
        root, detect_lines=True, line_detect_native=True, line_native_size=0,
        line_samples=HORIZONTAL_CHAIN.shape[1], line_min_length=0.0, **kwargs
    )
    data._source_lines = lambda record, idx, frame, cache: (HORIZONTAL_CHAIN, FISH_SIZE)
    return data


def test_each_view_s_lines_are_mapped_with_that_view_s_own_camera(tiny_root):
    """The merge question: the line path used to take THE camera of the sample, singular.

    With a camera per view that single camera would be one view's lens applied to every view's
    lines, which places them in pixels no view ever showed. It is the quiet kind of wrong: the
    shapes all match and the plumb line residual still returns a number. So the lines of each view
    are checked against `map_fisheye_pixels` with the camera THAT view was resampled to, read back
    out of the sample's own per view truth fields.
    """
    from training.camera_augmentation import AugCamera, map_fisheye_pixels

    data = line_loader(tiny_root, camera_aug_per_view_fraction=1.0)
    random.seed(7)
    sample = data[0]
    names = {code: name for name, code in MODEL_CODES.items()}
    cameras = [
        AugCamera(names[int(sample["aug_model"][v])], float(sample["aug_fov_true"][v]),
                  float(sample["aug_alpha_true"][v]))
        for v in range(2)
    ]
    assert cameras[0] != cameras[1], "this sample did not get two different cameras at all"

    for view, camera in enumerate(cameras):
        assert int(sample["line_count"][view]) == 1, "the pinned chain has to survive the map"
        expected, imaged = map_fisheye_pixels(HORIZONTAL_CHAIN, camera, data.image_size)
        assert imaged.all(), "the pinned chain has to be inside every drawn camera"
        assert torch.allclose(sample["line_pixels"][view, 0], torch.from_numpy(expected[0]), atol=1e-5)

    # The control: the two views really are mapped differently, so the check above can fail.
    assert not torch.allclose(sample["line_pixels"][0, 0], sample["line_pixels"][1, 0])


def test_sharing_one_camera_still_maps_every_view_the_same_way(tiny_root):
    """The case that existed before, unchanged: one camera, so both views land on one answer."""
    from training.camera_augmentation import AugCamera, map_fisheye_pixels

    data = line_loader(tiny_root, camera_aug_per_view_fraction=0.0)
    random.seed(7)
    sample = data[0]
    camera = AugCamera(
        {code: name for name, code in MODEL_CODES.items()}[int(sample["aug_model"])],
        float(sample["aug_fov_true"]), float(sample["aug_alpha_true"]),
    )
    expected, _ = map_fisheye_pixels(HORIZONTAL_CHAIN, camera, data.image_size)
    for view in range(2):
        assert torch.allclose(sample["line_pixels"][view, 0], torch.from_numpy(expected[0]), atol=1e-5)


def test_a_camera_list_that_does_not_cover_every_view_is_refused(tiny_root):
    """Rather than silently reusing one camera, which is the failure this merge had to avoid."""
    data = line_loader(tiny_root, camera_aug_per_view_fraction=1.0)
    images = torch.zeros(2, 3, data.image_size, data.image_size)
    frames = [np.zeros((FISH_SIZE, FISH_SIZE, 3), dtype=np.uint8)] * 2
    with pytest.raises(ValueError, match="one camera per view"):
        data._detect_lines_on_source(images, None, frames, [sample_camera(np.random.default_rng(0), None)])


# ---------------------------------------------------------------------------------------------------
# 4. the logging


def test_view_spread_is_zero_for_one_camera_and_grows_with_disagreement():
    same = torch.tensor([0.5, 0.5, 0.5, 0.5])
    assert train.view_spread(same, 2) == pytest.approx(0.0)
    apart = torch.tensor([0.4, 0.6, 0.1, 0.9])
    assert train.view_spread(apart, 2) > train.view_spread(torch.tensor([0.45, 0.55, 0.4, 0.6]), 2)
    # nothing to compare: one view per scene, or a count that does not divide
    assert train.view_spread(same, 4) is None
    assert train.view_spread(same, 3) is None


def test_camera_stats_report_the_spread_over_the_views():
    """Two scenes of two views: the means stay what they were, the spread tells them apart."""
    def result(alphas, fx=0.3):
        k = torch.tensor([[fx, fx, 0.5, 0.5, a] for a in alphas])
        return edict(fxfycxcy=k, c2w=torch.zeros(len(alphas) // 2, 2, 4, 4))

    flat = train.camera_stats(result([0.6, 0.6, 0.6, 0.6]), "ucm")
    assert flat["camera/alpha"] == pytest.approx(0.6)
    assert flat["camera/alpha_spread"] == pytest.approx(0.0)
    assert flat["camera/fx_norm_spread"] == pytest.approx(0.0)
    assert flat["camera/fov_deg_spread"] == pytest.approx(0.0)

    spread = train.camera_stats(result([0.5, 0.7, 0.55, 0.65]), "ucm")
    assert spread["camera/alpha"] == pytest.approx(flat["camera/alpha"])  # same mean
    assert spread["camera/alpha_spread"] > 0.05, "the spread has to see what the mean hides"


def test_camera_stats_without_c2w_report_the_means_only():
    """The shape of the batch is unknown then, and a wrong spread is worse than none."""
    k = torch.tensor([[0.3, 0.3, 0.5, 0.5, 0.6]]).repeat(4, 1)
    stats = train.camera_stats(edict(fxfycxcy=k), "ucm")
    assert stats["camera/alpha"] == pytest.approx(0.6)
    assert not [key for key in stats if key.endswith("_spread")]


def per_view_batch(fov_true, alpha_true, codes):
    return {
        "aug_fov_true": torch.tensor(fov_true),
        "aug_alpha_true": torch.tensor(alpha_true),
        "aug_model": torch.tensor(codes),
    }


def fx_for(fov, alpha=0.0):
    """The focal length, normalized by the image width, of a UCM camera with this field of view."""
    from training.camera_augmentation import ucm_rho_norm

    return 0.5 / float(ucm_rho_norm(math.radians(fov) / 2.0, alpha))


def test_aug_stats_score_every_view_against_its_own_camera():
    """Per view truth, per view prediction: right on average is not right per view."""
    fov_true = [[120.0, 180.0]]
    alpha_true = [[0.4, 0.4]]
    exact = torch.tensor([[fx_for(f, 0.4), 0.0, 0.0, 0.0, 0.4] for f in fov_true[0]])
    batch = per_view_batch(fov_true, alpha_true, [[MODEL_CODES["ucm"]] * 2])

    stats = train.aug_stats(edict(fxfycxcy=exact), batch, "ucm")
    assert stats["aug/fov_err_deg_per_view"] == pytest.approx(0.0, abs=1e-3)

    # the two views swapped: every single view is wrong
    swapped = exact.flip(0).contiguous()
    wrong = train.aug_stats(edict(fxfycxcy=swapped), batch, "ucm")
    assert wrong["aug/fov_err_deg_per_view"] > 20.0

    # this sample has two cameras, so it carries no per sample reading at all, in either direction
    for reading in (stats, wrong):
        assert not [key for key in reading if "per_view" not in key], reading


def test_aug_stats_leave_a_sample_of_several_cameras_out_of_the_per_sample_reading():
    """The bias this avoids, with a prediction that is exactly right for every view.

    Averaging the focal lengths of two different cameras and asking what field of view that average
    has is not the average field of view, because the mapping is curved. The sample below is a
    120 degree and a 180 degree camera, both predicted perfectly; counting it per sample would read
    over four degrees of error out of a model that made none, four times the abort threshold of the
    plan, and as a bias it would not average away over the steps of a run.
    """
    fov_true = [[120.0, 180.0]]
    exact = torch.tensor([[fx_for(f, 0.4), 0.0, 0.0, 0.0, 0.4] for f in fov_true[0]])
    batch = per_view_batch(fov_true, [[0.4, 0.4]], [[MODEL_CODES["ucm"]] * 2])
    assert "aug/fov_err_deg" not in train.aug_stats(edict(fxfycxcy=exact), batch, "ucm")

    # what it would have read, computed here so the size of the avoided error is on the record
    mean_fx = exact[:, 0].mean()
    would_be = abs(math.degrees(2.0 * float(
        camera_theta(0.5 / mean_fx, "ucm", torch.tensor(0.4), None)
    )) - sum(fov_true[0]) / 2.0)
    assert would_be > 4.0, would_be

    # the same two cameras in two samples of one camera each are counted, and score zero
    one_each = torch.tensor([[fx_for(f, 0.4), 0.0, 0.0, 0.0, 0.4] for f in fov_true[0] for _ in range(2)])
    split = per_view_batch([[120.0, 120.0], [180.0, 180.0]], [[0.4, 0.4]] * 2,
                           [[MODEL_CODES["ucm"]] * 2] * 2)
    stats = train.aug_stats(edict(fxfycxcy=one_each), split, "ucm")
    assert stats["aug/fov_err_deg"] == pytest.approx(0.0, abs=1e-3)
    assert stats["aug/fov_err_deg_ucm"] == pytest.approx(0.0, abs=1e-3)


def test_aug_stats_drop_a_mixed_sample_even_when_one_model_was_drawn():
    """Two UCM cameras of different field of view are two cameras, not one.

    A run with `camera_aug_mix` of a single model draws the same code for every view, so a rule that
    only looked at the model would never drop anything and the per model keys would carry the full
    bias. The rule compares the cameras.
    """
    fov_true = [[130.0, 190.0]]
    exact = torch.tensor([[fx_for(f, 0.45), 0.0, 0.0, 0.0, 0.45] for f in fov_true[0]])
    batch = per_view_batch(fov_true, [[0.45, 0.45]], [[MODEL_CODES["ucm"]] * 2])
    stats = train.aug_stats(edict(fxfycxcy=exact), batch, "ucm")
    assert "aug/fov_err_deg_ucm" not in stats, "a mixed sample must not reach the per model split"
    assert stats["aug/fov_err_deg_per_view_ucm"] == pytest.approx(0.0, abs=1e-3)


def perfect_predictions(batch):
    """`result.fxfycxcy` of a model that got every view of every sample exactly right."""
    fov = batch["aug_fov_true"].float()
    alpha = batch["aug_alpha_true"].float()
    if fov.dim() == 1:  # one camera per sample, repeated over its views
        views = batch["image"].shape[1]
        fov = fov[:, None].expand(-1, views)
        alpha = alpha[:, None].expand(-1, views)
    fx = torch.tensor([[fx_for(float(f), float(a)) for f, a in zip(row_f, row_a)]
                       for row_f, row_a in zip(fov, alpha)])
    k = torch.stack([fx, fx, torch.full_like(fx, 0.5), torch.full_like(fx, 0.5), alpha], dim=-1)
    return k.reshape(-1, 5)


@pytest.mark.parametrize("fraction", [0.0, 1.0 / 3.0, 1.0])
def test_a_perfect_estimator_scores_zero_at_every_fraction(tiny_root, fraction):
    """The floor of the metric itself, measured the way a sieve would read it.

    Real samples out of the loader, a prediction that is exactly the camera each view was drawn
    with, and both readings have to be zero whatever share of the samples got a camera per view.
    A key with a floor that depends on the fraction would make the two arms of a sieve incomparable,
    and the plan aborts on one degree.
    """
    from torch.utils.data import DataLoader

    data = loader(tiny_root, camera_aug_per_view_fraction=fraction, data_repeat=32)
    random.seed(31)
    batches = list(DataLoader(data, batch_size=8))[:4]
    assert batches, "the fixture has to produce samples"

    for batch in batches:
        stats = train.aug_stats(
            edict(fxfycxcy=perfect_predictions(batch)), batch, "ucm"
        )
        for key, value in stats.items():
            limit = 1e-3 if "fov" in key else 1e-5
            assert abs(value) < limit, f"fraction {fraction}, {key} reads {value}"
    # the per view key is always there, the per sample one only when a one camera sample was drawn
    assert "aug/fov_err_deg_per_view" in stats
    if fraction == 0.0:
        assert "aug/fov_err_deg" in stats


def test_aug_stats_keep_the_meaning_of_a_key_when_the_truth_changes_shape():
    """The key that decides a sieve must mean the same at any `camera_aug_per_view_fraction`.

    Same predictions, same cameras, every view of the sample drawn from one camera, once reported
    as a scalar per sample and once as one value per view. A key whose reduction depended on that
    shape would make a run at fraction zero and a run above it incomparable, and the plan aborts on
    a difference of one degree.
    """
    fov, alpha = 150.0, 0.4
    # the views scatter by three percent around a focal length that is right on average
    scatter = torch.tensor([0.97, 1.0, 1.03])
    k = torch.stack([fx_for(fov, alpha) * scatter, fx_for(fov, alpha) * scatter,
                     torch.full((3,), 0.5), torch.full((3,), 0.5), torch.full((3,), alpha)], dim=1)

    per_sample = {
        "aug_fov_true": torch.tensor([fov]),
        "aug_alpha_true": torch.tensor([alpha]),
        "aug_model": torch.tensor([MODEL_CODES["ucm"]]),
    }
    per_view = per_view_batch([[fov] * 3], [[alpha] * 3], [[MODEL_CODES["ucm"]] * 3])

    scalar_shape = train.aug_stats(edict(fxfycxcy=k), per_sample, "ucm")
    view_shape = train.aug_stats(edict(fxfycxcy=k), per_view, "ucm")

    assert sorted(scalar_shape) == sorted(view_shape), "both shapes have to log the same keys"
    for key in scalar_shape:
        assert scalar_shape[key] == pytest.approx(view_shape[key], abs=1e-4, rel=1e-4), key
    # and the two readings really are two different numbers, so this is not a vacuous comparison
    assert view_shape["aug/fov_err_deg_per_view"] > 2.0 * view_shape["aug/fov_err_deg"] + 1.0
    assert view_shape["aug/alpha_err_per_view"] == pytest.approx(view_shape["aug/alpha_err"])


def test_aug_stats_split_per_view_truth_by_the_drawn_model():
    """A scene with a pinhole view and a fisheye view lands in both per view buckets.

    The per sample split drops such a scene instead, because a sample drawn from two models belongs
    to neither bucket and counting it under the model of its first view would be a quiet lie.
    """
    k = torch.tensor([[0.5, 0.5, 0.5, 0.5, 0.0], [0.3, 0.3, 0.5, 0.5, 0.0]])
    batch = per_view_batch([[90.0, 160.0]], [[0.0, 0.0]],
                           [[MODEL_CODES["pinhole"], MODEL_CODES["fisheye"]]])
    stats = train.aug_stats(edict(fxfycxcy=k), batch, "ucm")
    assert "aug/fov_err_deg_per_view_pinhole" in stats
    assert "aug/fov_err_deg_per_view_fisheye" in stats
    # 0.5 is a 90 degree pinhole, which is what the first view was drawn from
    assert stats["aug/fov_err_deg_per_view_pinhole"] == pytest.approx(0.0, abs=1e-3)
    assert not [key for key in stats if key.startswith("aug/fov_err_deg_") and "per_view" not in key]

    # a scene whose views agree on the model is still split per sample, as it always was
    agreeing = per_view_batch([[90.0, 90.0]], [[0.0, 0.0]], [[MODEL_CODES["pinhole"]] * 2])
    assert "aug/fov_err_deg_pinhole" in train.aug_stats(edict(fxfycxcy=k), agreeing, "ucm")


@pytest.mark.parametrize("shape", ["scalar", "per_view"])
def test_aug_stats_ignore_the_views_padded_up_to_ten(shape):
    """Fewer true views than predicted ones: the padding repeats a view and carries no camera.

    The two real views are a 90 degree pinhole and the padding is not, so a reading that averaged
    the padded views in would be visibly wrong. Which views are real is read off the images, so it
    works for a scalar true field as well, where the field itself cannot say how many there are.
    """
    real = torch.tensor([[0.5, 0.5, 0.5, 0.5, 0.0]]).repeat(2, 1)
    padded = torch.tensor([[0.2, 0.2, 0.5, 0.5, 0.0]]).repeat(2, 1)
    k = torch.cat([real, padded], dim=0)
    if shape == "per_view":
        batch = per_view_batch([[90.0, 90.0]], [[0.0, 0.0]], [[MODEL_CODES["pinhole"]] * 2])
    else:
        batch = {
            "aug_fov_true": torch.tensor([90.0]),
            "aug_alpha_true": torch.tensor([0.0]),
            "aug_model": torch.tensor([MODEL_CODES["pinhole"]]),
        }
    batch["image"] = torch.zeros(1, 2, 3, 4, 4)  # two real views, the other two are padding
    stats = train.aug_stats(edict(fxfycxcy=k), batch, "ucm")
    assert stats["aug/fov_err_deg"] == pytest.approx(0.0, abs=1e-3)
    assert stats["aug/fov_err_deg_per_view"] == pytest.approx(0.0, abs=1e-3)

    # A per view true field says how many views there are by its own shape. A scalar one does not,
    # so without the images there is nothing left to read the count off and the padding is averaged
    # in, which is what the line that consults the images prevents.
    del batch["image"]
    blind = train.aug_stats(edict(fxfycxcy=k), batch, "ucm")
    if shape == "per_view":
        assert blind["aug/fov_err_deg"] == pytest.approx(0.0, abs=1e-3)
    else:
        assert blind["aug/fov_err_deg"] > 10.0


# ---------------------------------------------------------------------------------------------------
# 5. cost, reported not asserted


def test_per_view_remap_cost(tiny_root, capsys):
    """One camera per view means one remap table per view, which is the price of this feature.

    The tiny fixture renders 32 px and does not show the real cost. Measured at the training size,
    256 px and ten views on the development machine: 265 ms per sample with one camera for the
    sample, 643 ms with one per view, so a remap table costs about 42 ms and a remap about 22 ms.
    At a fraction of a third that is roughly 50 percent more loader work per sample, which the
    dataloader workers have to cover or the GPU waits.
    """
    import time

    lines = []
    for fraction in (0.0, 1.0):
        data = loader(tiny_root, camera_aug_per_view_fraction=fraction)
        random.seed(1)
        data[0]  # warm whatever caches there are
        start = time.perf_counter()
        for _ in range(5):
            data[0]
        per_sample = (time.perf_counter() - start) / 5 * 1000.0
        lines.append(f"fraction {fraction:3.1f}  {per_sample:7.2f} ms per sample of 2 views")
    with capsys.disabled():
        print("\n" + "\n".join(lines))
