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
from training.camera_augmentation import (
    DEFAULT_PER_VIEW_FRACTION,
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
@pytest.mark.parametrize("camera_per_view", [True, False])
def test_the_parameter_set_does_not_depend_on_the_switch(camera_per_view, monkeypatch):
    """Both arms carry the same keys, so one checkpoint serves the comparison run and the real run."""
    model = build("eucm", monkeypatch, camera_per_view=camera_per_view)
    keys = set(model.state_dict())
    assert {"alpha_head.weight", "alpha_head_view.weight", "beta_head_view.bias"} <= keys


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


def test_aug_stats_score_every_view_against_its_own_camera():
    """Per view truth, per view prediction: right on average is not right any more."""
    from training.camera_augmentation import ucm_rho_norm

    def fx_for(fov, alpha):
        return 0.5 / float(ucm_rho_norm(math.radians(fov) / 2.0, alpha))

    fov_true = [[120.0, 180.0]]
    alpha_true = [[0.4, 0.4]]
    exact = torch.tensor([[fx_for(f, 0.4), 0.0, 0.0, 0.0, 0.4] for f in fov_true[0]])
    batch = per_view_batch(fov_true, alpha_true, [[MODEL_CODES["ucm"]] * 2])

    stats = train.aug_stats(edict(fxfycxcy=exact), batch, "ucm")
    assert stats["aug/fov_err_deg"] == pytest.approx(0.0, abs=1e-3)

    # the two views swapped: the mean focal length is unchanged, every single view is wrong
    swapped = exact.flip(0).contiguous()
    wrong = train.aug_stats(edict(fxfycxcy=swapped), batch, "ucm")
    assert wrong["aug/fov_err_deg"] > 20.0

    # and the per sample reading of the same numbers, which averages the views, misses that
    per_sample = {
        "aug_fov_true": torch.tensor([150.0]),
        "aug_alpha_true": torch.tensor([0.4]),
        "aug_model": torch.tensor([MODEL_CODES["ucm"]]),
    }
    assert train.aug_stats(edict(fxfycxcy=exact), per_sample, "ucm")["aug/fov_err_deg"] == \
        pytest.approx(train.aug_stats(edict(fxfycxcy=swapped), per_sample, "ucm")["aug/fov_err_deg"])


def test_aug_stats_split_per_view_truth_by_the_drawn_model():
    """A scene with a pinhole view and a fisheye view lands in both buckets."""
    k = torch.tensor([[0.5, 0.5, 0.5, 0.5, 0.0], [0.3, 0.3, 0.5, 0.5, 0.0]])
    batch = per_view_batch([[90.0, 160.0]], [[0.0, 0.0]],
                           [[MODEL_CODES["pinhole"], MODEL_CODES["fisheye"]]])
    stats = train.aug_stats(edict(fxfycxcy=k), batch, "ucm")
    assert "aug/fov_err_deg_pinhole" in stats and "aug/fov_err_deg_fisheye" in stats
    assert stats["aug/fov_err_deg_pinhole"] == pytest.approx(0.0, abs=1e-3)  # 0.5 is a 90 degree pinhole


def test_aug_stats_ignore_the_views_padded_up_to_ten():
    """Fewer true views than predicted ones: the padding repeats a view and carries no camera."""
    k = torch.tensor([[0.5, 0.5, 0.5, 0.5, 0.0]]).repeat(4, 1)
    batch = per_view_batch([[90.0, 90.0]], [[0.0, 0.0]], [[MODEL_CODES["pinhole"]] * 2])
    stats = train.aug_stats(edict(fxfycxcy=k), batch, "ucm")
    assert stats["aug/fov_err_deg"] == pytest.approx(0.0, abs=1e-3)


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
