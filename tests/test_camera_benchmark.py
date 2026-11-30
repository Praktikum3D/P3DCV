"""The success criteria harness: one checkpoint against cameras whose true parameters we know.

The weekend goal is measured by three numbers, and every one of them is only worth reading if the
harness that produced it is trustworthy:

* the field of view error per test camera, which needs the true field of view to be exact (it comes
  out of the remap, so it is exact by construction) and the predicted one to be read with the right
  formula (there is a different one per camera model, and getting it wrong moves the number by tens
  of degrees),
* the alpha error, which needs the true alpha of an equidistant camera to be its UCM fit,
* PSNR and SSIM, which are only comparable between two checkpoints if both are scored on exactly the
  same pixels, so the mask must be a function of the TEST camera and of nothing else.

Plus the thing that makes a comparison a comparison at all: two runs of the harness have to feed the
model the same frames, which is why the frame selection hangs off a seed and nothing else.

The optional `--refine` stage is measured by the same standard, from the other side: it may add
columns and it may not touch anything that was there before, because the numbers already in the log
were produced without it.

The model forward cannot run on a GTX 1660 (xformers wants compute capability 8.0), so these tests
replace the model with a stub that predicts a fixed camera. That is enough to pin everything the
harness itself computes; what the real network predicts is the subject of the cluster run.

Run from the repository root:
    pytest tests/test_camera_benchmark.py
"""

import csv
import math
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from easydict import EasyDict as edict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

cv2 = pytest.importorskip("cv2")

from PIL import Image  # noqa: E402

import evaluate  # noqa: E402
import scripts.camera_benchmark as bench  # noqa: E402
from erayzer_core.model.utils_gaussian import camera_theta  # noqa: E402
from training.camera_augmentation import (  # noqa: E402
    FISH_SIZE,
    AugCamera,
    fit_ucm_alpha,
    focal_for_fov,
    remap_views,
    ucm_rho_norm,
    ucm_theta_max,
)

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG = os.path.join(REPO_ROOT, "config", "erayzer_train_tartanair.yaml")


# --- the fixed test camera list ---------------------------------------------------------------


def test_the_camera_list_is_the_documented_one():
    """Fifteen cameras, three families, no randomness and no duplicate row names."""
    cameras = bench.test_cameras()
    names = [bench.camera_name(camera) for camera in cameras]
    assert names == [
        "pinhole_060", "pinhole_090", "pinhole_120",
        "fisheye_120", "fisheye_150", "fisheye_195",
        "ucm_130_a040", "ucm_130_a062", "ucm_130_a080",
        "ucm_160_a040", "ucm_160_a062", "ucm_160_a080",
        "ucm_190_a040", "ucm_190_a062", "ucm_190_a080",
    ]
    assert len(set(names)) == len(names)
    assert cameras == bench.test_cameras(), "the list must not depend on call order or on a seed"


def test_every_ucm_test_camera_can_reach_its_field_of_view():
    """theta_max(alpha) > fov / 2, otherwise the camera has no focal length at all."""
    for camera in bench.test_cameras():
        if camera.model != "ucm":
            continue
        half = math.radians(camera.fov_deg) / 2.0
        assert half < ucm_theta_max(float(camera.alpha)), camera
        # And the constructive proof: a focal length exists and puts the half angle on the edge.
        f = focal_for_fov("ucm", camera.fov_deg, 256, camera.alpha)
        assert ucm_rho_norm(half, float(camera.alpha)) * f == pytest.approx(128.0)


def test_the_fields_of_view_cover_the_required_range():
    """The criterion is stated for 60 to 195 degrees, so the list has to span it."""
    cameras = bench.test_cameras()
    fovs = [camera.fov_deg for camera in cameras]
    assert min(fovs) == 60.0 and max(fovs) == 195.0
    assert all(60.0 <= fov <= 195.0 for fov in fovs)
    assert all(fov < 180.0 for camera, fov in zip(cameras, fovs) if camera.model == "pinhole")
    assert sorted({camera.model for camera in cameras}) == ["fisheye", "pinhole", "ucm"]
    # The source camera is 195 degrees, so nothing wider can be resampled out of it.
    assert max(fovs) <= bench.FISH_FOV_DEG


def test_the_true_alpha_of_every_camera_is_defined():
    """Exact for pinhole and UCM, the fit of the true mapping for the equidistant fisheye."""
    for camera in bench.test_cameras():
        alpha = bench.true_alpha(camera)
        assert math.isfinite(alpha)
        if camera.model == "pinhole":
            assert alpha == 0.0
        elif camera.model == "ucm":
            assert alpha == pytest.approx(float(camera.alpha))
        else:
            assert alpha == pytest.approx(fit_ucm_alpha(camera.fov_deg))
            assert 0.0 < alpha < 1.0


# --- the remap gives back the camera that was asked for ----------------------------------------


@pytest.mark.parametrize("camera", bench.test_cameras(), ids=bench.camera_name)
def test_the_remap_intrinsics_round_trip_to_the_requested_field_of_view(camera):
    """The focal length `remap_views` reports, read back with the model's own law, is the input fov.

    This is the link between the true value in the report and the camera the pixels actually come
    from: if the remap and `fov_from_fx` disagreed, every error in the table would be that
    disagreement rather than the model's.
    """
    size = 64
    exact = focal_for_fov(camera.model, camera.fov_deg, size, camera.alpha)
    alpha = None if camera.alpha is None else torch.tensor([float(camera.alpha)], dtype=torch.float64)
    recovered = bench.fov_from_fx(torch.tensor([exact / size], dtype=torch.float64), camera.model, alpha)
    assert float(recovered.item()) == pytest.approx(camera.fov_deg, abs=1e-6)

    # And the remap really hands back that focal length, up to the float32 it stores it in.
    frame = np.zeros((FISH_SIZE, FISH_SIZE, 3), dtype=np.uint8)
    _, _, intrinsics, _ = remap_views([frame], camera, size, supersample=1)
    assert float(intrinsics[0]) == pytest.approx(exact, rel=1e-6)
    assert float(intrinsics[1]) == pytest.approx(exact, rel=1e-6)
    assert float(intrinsics[2]) == size / 2.0 and float(intrinsics[3]) == size / 2.0


# --- reading the predicted camera --------------------------------------------------------------


def test_fov_from_fx_follows_the_law_of_every_camera_model():
    """One formula per model, written out independently of `camera_theta` here."""
    fx = torch.tensor([0.5, 0.29383, 0.75], dtype=torch.float64)
    rho = 0.5 / fx

    pinhole = bench.fov_from_fx(fx, "pinhole")
    assert torch.allclose(pinhole, torch.rad2deg(2.0 * torch.atan(rho)))
    assert float(bench.fov_from_fx(torch.tensor([0.5], dtype=torch.float64), "pinhole")) == pytest.approx(90.0)

    fisheye = bench.fov_from_fx(fx, "fisheye")
    assert torch.allclose(fisheye, torch.rad2deg(2.0 * rho))

    alpha = torch.full_like(fx, 0.62)
    ucm = bench.fov_from_fx(fx, "ucm", alpha)
    # Forward direction: the recovered half angle projects back onto the image edge radius.
    half = torch.deg2rad(ucm) / 2.0
    assert torch.allclose(torch.sin(half) / (alpha + (1 - alpha) * torch.cos(half)), rho, atol=1e-12)

    beta = torch.ones_like(fx)
    eucm = bench.fov_from_fx(fx, "eucm", alpha, beta)
    assert torch.equal(eucm, ucm), "an EUCM camera with beta one is a UCM camera"
    assert not torch.allclose(ucm, pinhole), "the models must not collapse onto one formula"
    assert not torch.allclose(ucm, fisheye)


def test_fov_from_fx_matches_what_training_logs():
    """The harness and `train.camera_stats` have to report the same number for the same prediction."""
    import train

    fx = torch.tensor([0.31, 0.33], dtype=torch.float32)
    alpha = torch.tensor([0.55, 0.57], dtype=torch.float32)
    result = edict(fxfycxcy=torch.stack([fx, fx, fx, fx, alpha], dim=-1))
    logged = train.camera_stats(result, "ucm")["camera/fov_deg"]
    # camera_stats averages the angle over the views and converts once, which is the same number.
    expected = float(bench.fov_from_fx(fx, "ucm", alpha).mean())
    assert logged == pytest.approx(expected, rel=1e-5)


@pytest.mark.parametrize("camera_model,width", [("pinhole", 4), ("fisheye", 4), ("ucm", 5), ("eucm", 6)])
def test_predicted_camera_reads_the_right_columns(camera_model, width):
    values = torch.tensor([[0.3, 0.3, 0.5, 0.5, 0.62, 1.0][:width]] * 4)
    fov, alpha = bench.predicted_camera(values, camera_model)
    assert fov == pytest.approx(float(bench.fov_from_fx(torch.tensor([0.3]), camera_model,
                                                        torch.tensor([0.62]) if width >= 5 else None,
                                                        torch.tensor([1.0]) if width >= 6 else None)))
    assert alpha == (pytest.approx(0.62) if camera_model in ("ucm", "eucm") else None)


def test_predicted_camera_refuses_a_checkpoint_without_the_extra_intrinsics():
    """A pinhole checkpoint read as a UCM one would silently report a wrong field of view."""
    with pytest.raises(ValueError, match="needs 5"):
        bench.predicted_camera(torch.rand(4, 4), "ucm")


# --- the same pixels for every model ------------------------------------------------------------


def camera_intrinsics(camera, size=64):
    f = focal_for_fov(camera.model, camera.fov_deg, size, camera.alpha)
    return torch.tensor([f, f, size / 2.0, size / 2.0], dtype=torch.float32)


@pytest.mark.parametrize("camera", bench.test_cameras()[::4], ids=bench.camera_name)
def test_the_scoring_mask_depends_on_the_test_camera_only(camera):
    """Two checkpoints with different camera models score the identical pixel set."""
    size = 64
    frame = np.zeros((FISH_SIZE, FISH_SIZE, 3), dtype=np.uint8)
    _, valid, intrinsics, _ = remap_views([frame], camera, size, supersample=1)
    masks = [bench.scoring_mask(valid[:1], intrinsics, size, size, "circle") for _ in range(2)]
    assert torch.equal(masks[0], masks[1])
    # Nothing in the signature can carry a predicted camera: the only inputs are the remap mask and
    # the true intrinsics of the test camera, both of which are the same for every checkpoint.
    assert masks[0].shape == (1, 1, size, size)
    assert masks[0].sum() > 0, "a test camera that scores no pixel at all would be meaningless"


def test_the_circle_mask_is_the_remap_mask_inside_the_image_circle():
    size = 64
    camera = AugCamera("fisheye", 150.0)
    frame = np.zeros((FISH_SIZE, FISH_SIZE, 3), dtype=np.uint8)
    _, valid, intrinsics, _ = remap_views([frame], camera, size, supersample=1)
    disc = evaluate.image_circle_disc(intrinsics.reshape(1, -1), size, size)
    assert torch.equal(bench.scoring_mask(valid[:1], intrinsics, size, size, "circle"), valid[:1] * disc)
    assert torch.equal(bench.scoring_mask(valid[:1], intrinsics, size, size, "valid"), valid[:1])
    assert bench.scoring_mask(valid[:1], intrinsics, size, size, "full") is None
    with pytest.raises(ValueError, match="unknown mask mode"):
        bench.scoring_mask(valid[:1], intrinsics, size, size, "square")


def test_a_pinhole_test_camera_keeps_its_corners_only_without_the_circle():
    size = 64
    camera = AugCamera("pinhole", 60.0)
    frame = np.zeros((FISH_SIZE, FISH_SIZE, 3), dtype=np.uint8)
    _, valid, intrinsics, _ = remap_views([frame], camera, size, supersample=1)
    assert float(valid[:1].mean()) == pytest.approx(1.0), "a 60 degree pinhole is covered everywhere"
    circle = bench.scoring_mask(valid[:1], intrinsics, size, size, "circle")
    assert float(circle.mean()) == pytest.approx(math.pi / 4.0, abs=0.02)


# --- deterministic frame selection ---------------------------------------------------------------


def test_the_same_seed_picks_the_same_frames():
    lengths = [80, 65, 120, 88]
    first = bench.select_samples(lengths, 10, 4, 45, seed=7)
    second = bench.select_samples(lengths, 10, 4, 45, seed=7)
    assert first == second
    assert first != bench.select_samples(lengths, 10, 4, 45, seed=8)


def test_the_frames_of_a_sample_are_inside_its_trajectory():
    lengths = [80, 65, 12, 120]
    samples = bench.select_samples(lengths, 12, 4, 45, seed=3)
    assert len(samples) == 12
    for sample in samples:
        length = lengths[sample.trajectory]
        assert len(sample.frames) == 4
        assert list(sample.frames) == sorted(sample.frames)
        assert 0 <= min(sample.frames) and max(sample.frames) < length
    # All four trajectories are long enough for four views, so all four are used.
    assert {sample.trajectory for sample in samples} == {0, 1, 2, 3}


def test_a_trajectory_that_is_too_short_is_dropped():
    samples = bench.select_samples([3, 40], 4, 10, 20, seed=1)
    assert {sample.trajectory for sample in samples} == {1}
    with pytest.raises(ValueError, match="frames a sample needs"):
        bench.select_samples([3, 4], 2, 10, 20, seed=1)


# --- the CSV ---------------------------------------------------------------------------------------


def test_the_csv_schema_is_the_documented_one(tmp_path):
    assert bench.CSV_FIELDS == [
        "camera", "camera_model", "fov_true", "fov_pred_mean", "fov_pred_std", "fov_err", "fov_pass",
        "alpha_true", "alpha_pred_mean", "alpha_pred_std", "alpha_err",
        "psnr", "ssim", "mse", "mask_fraction", "RPA@5", "RPA@15", "RPA@30", "n_samples",
        "n_finite_fov", "n_finite_psnr",
    ]
    camera = AugCamera("ucm", 160.0, 0.62)
    records = [
        {"mse": 0.01, "psnr": 20.0, "ssim": 0.8, "mask_fraction": 0.7, "fov_pred": 158.0,
         "alpha_pred": 0.6, "RPA@5": 0.5, "RPA@15": 0.75, "RPA@30": 1.0},
        {"mse": 0.02, "psnr": 17.0, "ssim": 0.7, "mask_fraction": 0.7, "fov_pred": 164.0,
         "alpha_pred": 0.64, "RPA@5": 0.5, "RPA@15": 0.75, "RPA@30": 1.0},
    ]
    row = bench.summarise_camera(camera, "ucm_160_a062", records)
    assert row["fov_true"] == 160.0 and row["alpha_true"] == pytest.approx(0.62)
    assert row["fov_pred_mean"] == pytest.approx(161.0)
    assert row["fov_err"] == pytest.approx(3.0), "the mean of the per sample errors, not of the values"
    assert row["fov_pass"] == 1
    assert row["alpha_err"] == pytest.approx(0.02)
    assert row["n_samples"] == 2
    assert row["n_finite_fov"] == 2 and row["n_finite_psnr"] == 2

    path = str(tmp_path / "cameras.csv")
    bench.write_csv(path, [row])
    with open(path, encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        assert reader.fieldnames == bench.CSV_FIELDS
        written = list(reader)
    assert len(written) == 1 and written[0]["camera"] == "ucm_160_a062"
    assert float(written[0]["fov_err"]) == pytest.approx(3.0)


def test_a_camera_above_the_limit_fails():
    camera = AugCamera("fisheye", 195.0)
    records = [{"mse": 0.01, "psnr": 20.0, "ssim": 0.8, "mask_fraction": 0.7, "fov_pred": 182.0,
                "alpha_pred": None, "RPA@5": 0.0, "RPA@15": 0.0, "RPA@30": 0.0}]
    row = bench.summarise_camera(camera, "fisheye_195", records)
    assert row["fov_err"] == pytest.approx(13.0)
    assert row["fov_pass"] == 0
    text = bench.summary_text([row], {"checkpoint": "none"}, None)
    assert "FAIL" in text and "fisheye_195" in text


def sample_record(fov_pred, psnr=20.0):
    return {"mse": 0.01, "psnr": psnr, "ssim": 0.8, "mask_fraction": 0.7, "fov_pred": fov_pred,
            "alpha_pred": 0.6, "RPA@5": 0.5, "RPA@15": 0.75, "RPA@30": 1.0}


def test_samples_the_metrics_could_not_use_are_counted_and_warned_about():
    """A checkpoint that diverges on some samples must not be flattered by the mean of the rest."""
    camera = AugCamera("ucm", 190.0, 0.62)
    records = [
        sample_record(188.0),
        sample_record(float("nan")),
        sample_record(192.0, psnr=float("inf")),
    ]
    row = bench.summarise_camera(camera, "ucm_190_a062", records)
    assert row["n_samples"] == 3
    assert row["n_finite_fov"] == 2, "the NaN field of view does not count towards the mean"
    assert row["n_finite_psnr"] == 2, "an infinite psnr does not count either"
    assert row["fov_err"] == pytest.approx(2.0), "the mean is still taken over the usable samples"
    assert row["psnr"] == pytest.approx(20.0)

    assert bench.unstable_rows([row]) == [row]
    text = bench.summary_text([row], {"checkpoint": "none"}, None)
    assert "WARNING" in text
    assert "ucm_190_a062" in text and "fov 2 of 3" in text and "psnr 2 of 3" in text


def test_a_clean_run_carries_no_warning():
    camera = AugCamera("ucm", 190.0, 0.62)
    row = bench.summarise_camera(camera, "ucm_190_a062", [sample_record(188.0), sample_record(192.0)])
    assert row["n_finite_fov"] == row["n_finite_psnr"] == row["n_samples"] == 2
    assert bench.unstable_rows([row]) == []
    assert "WARNING" not in bench.summary_text([row], {"checkpoint": "none"}, None)


def test_a_camera_that_fails_on_every_sample_still_fails():
    """Dropping the unusable samples must not turn an all NaN camera into a pass."""
    camera = AugCamera("ucm", 190.0, 0.62)
    row = bench.summarise_camera(
        camera, "ucm_190_a062", [sample_record(float("nan")), sample_record(float("nan"))]
    )
    assert row["n_finite_fov"] == 0
    assert math.isnan(float(row["fov_err"]))
    assert row["fov_pass"] == 0
    text = bench.summary_text([row], {"checkpoint": "none"}, None)
    assert "FAIL" in text and "WARNING" in text


# --- end to end with a stubbed model ---------------------------------------------------------------


FAKE_FX = 0.32
"""Normalised focal length the stub predicts, whatever it is shown. Fixed so the table is known."""


class FakeRenderer:
    """Stands in for the Gaussian rasterizer: an image that depends on the camera it is handed.

    The rescoring renders the target views a second time with the refined camera, so a stub that
    ignored its intrinsics would let a rescoring that never changed the camera pass unnoticed. This
    one returns the model's own render scaled by the focal length factor it is given, which is
    exactly one when the camera did not move; the second render then reproduces the first bit for
    bit, which is what the harness side of the zero step control rests on.
    """

    def __init__(self, model):
        self.model = model
        self.calls = []

    def __call__(self, xyz, features, scaling, rotation, opacity, height, width, C2W, fxfycxcy):
        self.calls.append(
            edict(fxfycxcy=fxfycxcy.detach().clone(), C2W=C2W.detach().clone(),
                  xyz=xyz.detach().clone(), height=int(height), width=int(width))
        )
        factor = float(fxfycxcy[0, 0, 0]) / float(self.model.last_fx_px)
        return edict(render=(self.model.last_render * factor).clamp(0, 1))


class FakeModel:
    """Stands in for ERayZer: predicts one fixed camera and renders the input back, dimmed.

    xformers needs compute capability 8.0, so the real forward cannot run on this machine. What the
    stub has to reproduce is only the shape of the result the harness reads: the predicted
    intrinsics, the predicted poses, a render next to its target, and, for the rescoring, the frozen
    scene and the camera of the target views in pixels.
    """

    def __init__(self, camera_model, views):
        self.camera_model = camera_model
        self.views = views
        self.seen = []
        # The intrinsics every rebuilt pass was handed, so a test can read off that the third pass
        # really got the refined camera and not the predicted one again.
        self.overrides = []
        self.renderer = FakeRenderer(self)
        self.last_render = None
        self.last_fx_px = None

    def eval(self):
        return self

    def __call__(self, batch, fxfycxcy_override=None):
        images = batch["image"]
        b, v = images.shape[:2]
        size = int(images.shape[-1])
        self.seen.append(images.detach().clone())
        width = {"ucm": 5, "eucm": 6}.get(self.camera_model, 4)
        # Rounded to float32 before anything divides by it, which is the precision the camera comes
        # back in. Divided as a double it would miss one by a few parts in a billion and a control
        # that rests on a focal length factor of exactly one would be off in the sixth decimal.
        row = torch.tensor([FAKE_FX, FAKE_FX, 0.5, 0.5, 0.62, 1.0][:width], dtype=torch.float32).tolist()
        predicted_fx = row[0]
        factor = 1.0
        if fxfycxcy_override is not None:
            # The rebuilt pass, which is the real model building its scene with a camera handed in
            # from outside. The stub cannot build a scene, so it reports that camera as the one it
            # predicted and moves the image by the SQUARE of the focal length ratio: in the real
            # model the camera reaches the image twice, once through the Gaussians it builds and
            # once through the render, while `FakeRenderer` moves a frozen scene and so moves it
            # once. The two columns are therefore different numbers, which is what makes a rebuilt
            # column that quietly re-ran the rescoring visible; and at a ratio of one both still
            # reproduce the first render bit for bit.
            self.overrides.append(fxfycxcy_override.detach().clone())
            row = fxfycxcy_override.reshape(b * v, -1)[0].tolist()
            factor = (row[0] / predicted_fx) ** 2
        # The same camera in pixels, which is the form the real model hands to its renderer.
        row_px = [value * size for value in row[:4]] + list(row[4:])
        self.last_render = (images * 0.9 * factor).clamp(0, 1)
        self.last_fx_px = row_px[0]
        cloud = SimpleNamespace(
            _xyz=torch.zeros(2, 3), get_features=torch.zeros(2, 16, 3), _scaling=torch.zeros(2, 3),
            _rotation=torch.zeros(2, 4), _opacity=torch.zeros(2, 1),
        )
        return edict(
            render=self.last_render,
            target_image=images,
            fxfycxcy=torch.tensor([row] * (b * v), dtype=torch.float32, device=images.device),
            c2w=batch["c2w"].clone(),
            # Every view is an input view here, and every view is a target view too. The real model
            # draws a subset and the harness reads this field to gather the lines of a refinement
            # onto it.
            input_idx=torch.arange(v, device=images.device)[None],
            target_idx=torch.arange(v, device=images.device)[None],
            c2w_target=batch["c2w"].clone(),
            fxfycxcy_target=torch.tensor([[row_px] * v], dtype=torch.float32, device=images.device),
            gaussians=[cloud],
        )


def write_tartanair_tree(root, camera, frames, size):
    """A tiny unpacked TartanAir trajectory the dataset discovers like a real one."""
    traj = root / "Env" / "Data_hard" / "P000"
    image_dir = traj / f"image_{camera}"
    image_dir.mkdir(parents=True, exist_ok=True)
    grid = np.linspace(0, 255, size, dtype=np.uint8)
    for index in range(frames):
        pattern = np.stack(
            [
                np.broadcast_to(grid[None, :], (size, size)),
                np.broadcast_to(grid[:, None], (size, size)),
                np.full((size, size), (index * 17) % 256, dtype=np.uint8),
            ],
            axis=-1,
        )
        Image.fromarray(pattern).save(image_dir / f"{index:06d}_{camera}_image.png")
    poses = np.zeros((frames, 7), dtype=np.float64)
    poses[:, 0] = np.arange(frames) * 0.1
    poses[:, 6] = 1.0
    np.savetxt(traj / "pose_lcam_front.txt", poses)
    return str(root / "Env" / "Data_hard")


def run_benchmark(tmp_path, monkeypatch, camera_model="ucm", camera_set="remap", extra=()):
    views = 4
    size = 32
    source = "lcam_fish" if camera_set == "remap" else "lcam_front"
    data = write_tartanair_tree(tmp_path / f"data_{source}", source, 6, FISH_SIZE if camera_set == "remap" else 64)
    out_dir = tmp_path / f"out_{camera_model}_{camera_set}_{len(list(tmp_path.iterdir()))}"
    holder = {}

    def fake_build_model(config, device, rank):
        holder["model"] = FakeModel(str(config.model.get("camera_model", "pinhole")), views)
        return holder["model"]

    monkeypatch.setattr(evaluate, "build_model", fake_build_model)
    bench.main(
        [
            "--config", CONFIG,
            "--checkpoint", CONFIG,  # only has to exist, the stub never reads it
            "--data", data,
            "--out-dir", str(out_dir),
            "--camera-set", camera_set,
            "--samples", "1",
            "--device", "cpu",
            "--supersample", "1",
            "-s", "model.camera_model", camera_model,
            "-s", "model.image_tokenizer.image_size", str(size),
            "-s", "model.image_tokenizer.patch_size", "16",
            "-s", "training.num_views", str(views),
            "-s", "training.use_amp", "false",
            *extra,
        ]
    )
    return out_dir, holder["model"]


def read_rows(out_dir):
    with open(os.path.join(str(out_dir), "cameras.csv"), encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def test_a_whole_run_writes_the_table_the_summary_and_the_panels(tmp_path, monkeypatch):
    out_dir, model = run_benchmark(tmp_path, monkeypatch)
    rows = read_rows(out_dir)
    assert [row["camera"] for row in rows] == [bench.camera_name(c) for c in bench.test_cameras()]
    assert len(model.seen) == len(rows), "one forward pass per test camera"

    expected_fov = float(bench.fov_from_fx(torch.tensor([FAKE_FX]), "ucm", torch.tensor([0.62])))
    for row in rows:
        assert float(row["fov_pred_mean"]) == pytest.approx(expected_fov, abs=1e-3)
        assert float(row["fov_err"]) == pytest.approx(abs(expected_fov - float(row["fov_true"])), abs=1e-3)
        assert float(row["alpha_pred_mean"]) == pytest.approx(0.62, abs=1e-6)
        assert int(row["n_samples"]) == 1
        assert int(row["n_finite_fov"]) == 1 and int(row["n_finite_psnr"]) == 1
        assert 0.0 < float(row["mask_fraction"]) <= 1.0
        assert float(row["psnr"]) > 0.0

    for family in ["pinhole", "fisheye", "ucm"]:
        assert os.path.isfile(os.path.join(str(out_dir), f"panel_{family}.png"))
    summary = open(os.path.join(str(out_dir), "summary.txt"), encoding="utf-8").read()
    assert "mean field of view error over 15 cameras" in summary
    assert "PASS" in summary or "FAIL" in summary
    assert "frames, identical for every camera and every checkpoint" in summary
    assert "frames [0, 1, 3, 5]" in summary, "the frames have to be named, not just counted"
    assert "WARNING" not in summary, "the stub is stable, so nothing may be dropped from a mean"


def test_two_runs_feed_the_model_identical_frames(tmp_path, monkeypatch):
    """Determinism, the property that makes two checkpoints comparable at all."""
    first_dir, first = run_benchmark(tmp_path, monkeypatch)
    second_dir, second = run_benchmark(tmp_path, monkeypatch)
    assert len(first.seen) == len(second.seen)
    for a, b in zip(first.seen, second.seen):
        assert torch.equal(a, b)
    assert (
        open(os.path.join(str(first_dir), "cameras.csv"), encoding="utf-8").read()
        == open(os.path.join(str(second_dir), "cameras.csv"), encoding="utf-8").read()
    )


def test_two_camera_models_are_scored_on_the_same_pixels(tmp_path, monkeypatch):
    """The same mask for every model, measured through the whole harness rather than on the function."""
    ucm_dir, _ = run_benchmark(tmp_path, monkeypatch, camera_model="ucm")
    pinhole_dir, _ = run_benchmark(tmp_path, monkeypatch, camera_model="pinhole")
    ucm_rows = {row["camera"]: row for row in read_rows(ucm_dir)}
    pinhole_rows = {row["camera"]: row for row in read_rows(pinhole_dir)}
    assert set(ucm_rows) == set(pinhole_rows)
    for name, row in ucm_rows.items():
        assert row["mask_fraction"] == pinhole_rows[name]["mask_fraction"], name
        # The stub renders the input back, so the same pixel set also gives the same image scores.
        assert row["psnr"] == pinhole_rows[name]["psnr"], name
        assert row["ssim"] == pinhole_rows[name]["ssim"], name
    # The predicted camera does differ, which is what the mask must not depend on.
    assert ucm_rows["fisheye_195"]["fov_pred_mean"] != pinhole_rows["fisheye_195"]["fov_pred_mean"]


def test_the_front_set_scores_the_real_pinhole_frames(tmp_path, monkeypatch):
    out_dir, model = run_benchmark(tmp_path, monkeypatch, camera_model="pinhole", camera_set="front")
    rows = read_rows(out_dir)
    assert len(rows) == 1
    assert rows[0]["camera"] == "front_lcam_front"
    assert float(rows[0]["fov_true"]) == pytest.approx(bench.FRONT_FOV_DEG)
    assert float(rows[0]["alpha_true"]) == 0.0
    assert len(model.seen) == 1
    # No remap: the frames are the dataset's own resized views, so they fill the frame.
    assert float(model.seen[0].min()) >= 0.0 and float(model.seen[0].max()) <= 1.0


def test_the_front_fov_can_be_overridden(tmp_path, monkeypatch):
    out_dir, _ = run_benchmark(
        tmp_path, monkeypatch, camera_model="pinhole", camera_set="front", extra=("--front-fov", "85.5")
    )
    assert float(read_rows(out_dir)[0]["fov_true"]) == pytest.approx(85.5)


def test_every_summary_names_what_drew_the_images(tmp_path, monkeypatch):
    """The renderer and its tile mode are in the header of a plain run too, and they are read.

    They decide whether anything is drawn more than 90 degrees off axis, so they decide what psnr
    means on the wide cameras, and that is as true without `--refine` as with it. Checked on both
    settings rather than on the text alone: a line that always said the same thing would be a
    decoration, not a statement about the run.
    """
    plain_dir, _ = run_benchmark(tmp_path, monkeypatch)
    plain = open(os.path.join(str(plain_dir), "summary.txt"), encoding="utf-8").read()
    assert "  renderer gsplat, geer_tile_mode pbf\n" in plain
    assert "  beyond_90_deg no, cut at 90 degrees off axis\n" in plain

    wide_dir, _ = run_benchmark(
        tmp_path, monkeypatch,
        extra=("-s", "model.renderer", "geer", "-s", "model.geer_tile_mode", "projection"),
    )
    wide = open(os.path.join(str(wide_dir), "summary.txt"), encoding="utf-8").read()
    assert "  renderer geer, geer_tile_mode projection\n" in wide
    assert "  beyond_90_deg yes, the camera model's own range\n" in wide


def test_a_plain_summary_differs_from_the_old_one_only_by_the_renderer_lines(tmp_path, monkeypatch):
    """The one deliberate break in the byte identity of a plain run, pinned to its two lines.

    `cameras.csv` is the data set every evaluation of this project reads, and it gains nothing
    without `--refine`. `summary.txt` is read by people and gains exactly the two lines of
    `RENDERER_FIELDS`. The old file is reconstructed rather than remembered: the header the run
    really built, minus those two keys, is the header this script used to build, so removing the
    two lines from the file has to give that text back character for character.

    What that pins is the whole of the break and no more. The two lines exist once each, they sit
    together at the end of the header block, nothing was reordered or pulled along with them, and
    the data file gained nothing at all. What it cannot pin, because no self contained test can, is
    a later rewording of the body of the summary, which would move both sides of the comparison
    alike; the identity of a plain run against the version before this change was proven once with
    a sha256 of both files and is recorded in the commit that made the break.
    """
    captured = {}
    inner = bench.summary_text

    def recording(rows, header, baseline, samples=None):
        captured.update(rows=rows, header=dict(header), baseline=baseline, samples=samples)
        return inner(rows, header, baseline, samples)

    monkeypatch.setattr(bench, "summary_text", recording)
    out_dir, _ = run_benchmark(tmp_path, monkeypatch)

    # Nothing moved: the lines that were there before are in their old order, the two new ones sit
    # behind them, and `main` asserts that pairing against RENDERER_FIELDS itself.
    assert list(captured["header"]) == [
        "checkpoint", "config", "data", "camera_model", "camera_set", "samples", "seed", "mask",
        "image_size", "source", "renderer", "beyond_90_deg",
    ]

    text = open(os.path.join(str(out_dir), "summary.txt"), encoding="utf-8").read()
    lines = text.splitlines(True)
    added = [f"  {key} {captured['header'][key]}\n" for key in bench.RENDERER_FIELDS]
    assert len(added) == 2
    first = lines.index(added[0])
    assert lines[first + 1] == added[1], "the two lines are adjacent"
    assert lines[first + 2] == "\n", "and they close the header block"

    for line in added:
        assert lines.count(line) == 1, f"added once, not scattered through the file: {line!r}"
        lines.remove(line)
    old_header = {
        key: value for key, value in captured["header"].items() if key not in bench.RENDERER_FIELDS
    }
    assert "".join(lines) == inner(
        captured["rows"], old_header, captured["baseline"], captured["samples"]
    ), "the rest of a plain summary.txt is the text it always was"

    # And the file the evaluations read is untouched, which is the half of the identity that stays.
    with open(os.path.join(str(out_dir), "cameras.csv"), encoding="utf-8", newline="") as handle:
        assert csv.DictReader(handle).fieldnames == bench.CSV_FIELDS


def test_a_subset_of_cameras_can_be_selected(tmp_path, monkeypatch):
    out_dir, _ = run_benchmark(tmp_path, monkeypatch, extra=("--cameras", "pinhole_090,ucm_190_a062"))
    assert [row["camera"] for row in read_rows(out_dir)] == ["pinhole_090", "ucm_190_a062"]


# --- the optional refinement --------------------------------------------------------------------

needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA renderer")


def fake_outcome(factor=1.0, camera_model="ucm", **kwargs):
    """What a refinement of this focal length factor would hand back, without running one.

    The factor is what the rescoring reads out of the result, so a stub that left the two
    intrinsics at zero would have the reported field of view and the re rendered camera disagree,
    and every test built on it would be testing a contradiction.
    """
    initial = torch.ones(1, 4)
    moved = initial.clone()
    moved[:, 0] *= float(factor)
    moved[:, 1] *= float(factor)
    return bench.RefineResult(
        fxfycxcy=moved, initial_fxfycxcy=initial, camera_model=camera_model, history=[], **kwargs
    )


def test_the_refined_columns_exist_only_when_the_refinement_ran(tmp_path):
    """The schema of an ordinary run must not gain a column, not even an empty one.

    An always present pair of columns would already change the header line of every `cameras.csv`
    this project has, and with it every reader that was written against the old schema.
    """
    camera = AugCamera("fisheye", 195.0)
    plain = bench.summarise_camera(camera, "fisheye_195", [sample_record(180.0)])
    assert list(plain) == bench.CSV_FIELDS, "an unrefined row carries exactly the old fields"
    assert bench.csv_fields([plain]) == bench.CSV_FIELDS

    refined_record = dict(sample_record(180.0), fov_refined=193.0, psnr_refined=21.5,
                          ssim_refined=0.82, circle_drawn=1.0, circle_drawn_refined=0.94,
                          psnr_rebuilt=23.25, ssim_rebuilt=0.87)
    refined = bench.summarise_camera(camera, "fisheye_195", [refined_record])
    assert bench.csv_fields([refined]) == bench.CSV_FIELDS + bench.REFINE_FIELDS
    assert refined["fov_pred_refined"] == pytest.approx(193.0)
    assert refined["fov_err_refined"] == pytest.approx(2.0)
    assert refined["fov_err"] == pytest.approx(15.0), "the unrefined error stays what it was"
    assert refined["psnr_refined"] == pytest.approx(21.5)
    assert refined["ssim_refined"] == pytest.approx(0.82)
    assert refined["psnr"] == pytest.approx(20.0), "and the unrefined psnr stays what it was"
    assert refined["ssim"] == pytest.approx(0.8)
    assert refined["n_finite_psnr_refined"] == 1
    assert "n_finite_psnr_refined" in bench.REFINE_FIELDS, "a column, not a remark in the summary"
    assert refined["circle_drawn"] == pytest.approx(1.0)
    assert refined["circle_drawn_refined"] == pytest.approx(0.94)
    # The third pass travels with the other refined columns and is counted the same way.
    assert refined["psnr_rebuilt"] == pytest.approx(23.25)
    assert refined["ssim_rebuilt"] == pytest.approx(0.87)
    assert refined["n_finite_psnr_rebuilt"] == 1
    assert "n_finite_psnr_rebuilt" in bench.REFINE_FIELDS, "a column, not a remark in the summary"

    path = str(tmp_path / "cameras.csv")
    bench.write_csv(path, [refined], bench.csv_fields([refined]))
    with open(path, encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        assert reader.fieldnames == bench.CSV_FIELDS + bench.REFINE_FIELDS
        assert float(list(reader)[0]["fov_err_refined"]) == pytest.approx(2.0)

    # And the summary only grows the refinement block when there is one to report.
    assert "after the refinement" not in bench.summary_text([plain], {"checkpoint": "none"}, None)
    text = bench.summary_text([refined], {"checkpoint": "none"}, None)
    assert "after the refinement" in text and "fov_err_refined" in text


def test_a_refined_run_adds_the_refined_columns_and_touches_nothing_else(tmp_path, monkeypatch):
    """The headline property, measured through the whole harness: everything else is identical.

    The refinement itself is replaced by a fixed answer here, because the real one needs a CUDA
    renderer and because what is under test is the harness around it: that switching it on adds the
    refined columns and leaves every other character of the table exactly as it was.
    """
    plain_dir, _ = run_benchmark(tmp_path, monkeypatch)

    def fake_refine(result, camera_model, config, *, steps, image_weight, name="", **kwargs):
        fov, _ = bench.predicted_camera(result.fxfycxcy, camera_model)
        return fov + 3.0, fake_outcome(0.97, camera_model, num_lines=7)

    monkeypatch.setattr(bench, "refine_prediction", fake_refine)
    refined_dir, _ = run_benchmark(tmp_path, monkeypatch, extra=("--refine",))

    plain_rows = read_rows(plain_dir)
    refined_rows = read_rows(refined_dir)
    assert len(plain_rows) == len(refined_rows) == 15
    for before, after in zip(plain_rows, refined_rows):
        assert set(after) - set(before) == set(bench.REFINE_FIELDS)
        for field in bench.CSV_FIELDS:
            assert after[field] == before[field], field  # the strings, not the rounded values
        expected = float(before["fov_pred_mean"]) + 3.0
        assert float(after["fov_pred_refined"]) == pytest.approx(expected, abs=1e-3)
        assert float(after["fov_err_refined"]) == pytest.approx(
            abs(expected - float(after["fov_true"])), abs=1e-3
        )

    header = open(os.path.join(str(refined_dir), "cameras.csv"), encoding="utf-8").readline()
    assert header.strip().split(",") == bench.CSV_FIELDS + bench.REFINE_FIELDS
    # The negative control of the byte identity: with the refinement on, the file is NOT the same.
    assert (
        open(os.path.join(str(refined_dir), "cameras.csv"), encoding="utf-8").read()
        != open(os.path.join(str(plain_dir), "cameras.csv"), encoding="utf-8").read()
    )
    summary = open(os.path.join(str(refined_dir), "summary.txt"), encoding="utf-8").read()
    assert "after the refinement" in summary and "refine 200 steps" in summary
    assert "mean psnr after the refinement" in summary
    assert "rescore the target views rendered again with the refined camera" in summary
    # The caveat that lives in the docstring of `rescore_refined` has to reach the file that is
    # read, because a reader of this table will otherwise take d_psnr for a verdict.
    assert "d_psnr is not a verdict on the refinement" in summary
    assert "changing the camera alone costs psnr even when the camera is right" in summary
    assert "gain positive means the camera got closer to the truth" in summary
    assert "share of the scored image circle the render camera can draw" in summary


def test_the_rescoring_renders_the_target_views_with_the_refined_camera(tmp_path, monkeypatch):
    """What the second render is handed: the refined camera, the predicted poses, the frozen scene.

    The refinement moves the focal length and nothing else, so fx and fy of the target views have to
    come out scaled by its factor while the principal point and alpha stay where they were. A
    rescoring that quietly re-rendered with the PREDICTED camera would reproduce `psnr` exactly and
    look perfectly healthy in the table, which is why the intrinsics of the call are checked here
    and not just the number that falls out of it.
    """
    factor = 0.8
    monkeypatch.setattr(
        bench, "refine_prediction",
        lambda result, camera_model, config, **kwargs: (
            bench.predicted_camera(
                bench.refined_intrinsics(result.fxfycxcy, fake_outcome(factor, camera_model)),
                camera_model,
            )[0],
            fake_outcome(factor, camera_model, num_lines=5),
        ),
    )
    out_dir, model = run_benchmark(
        tmp_path, monkeypatch, extra=("--refine", "--cameras", "fisheye_150")
    )

    assert len(model.renderer.calls) == 1, "one second render per sample and test camera"
    call = model.renderer.calls[0]
    assert call.height == call.width == 32
    predicted = torch.tensor([[FAKE_FX * 32, FAKE_FX * 32, 16.0, 16.0, 0.62]] * 4)[None]
    assert torch.allclose(call.fxfycxcy[..., :2], predicted[..., :2] * factor, atol=1e-5)
    assert torch.equal(call.fxfycxcy[..., 2:], predicted[..., 2:]), "cx, cy and alpha do not move"
    assert call.C2W.shape == (1, 4, 4, 4), "the predicted poses of the target views, all of them"

    row = read_rows(out_dir)[0]
    # The stub renderer dims the image in proportion to the focal length it is given, so a camera
    # that really changed has to show up as a different score.
    assert float(row["psnr_refined"]) < float(row["psnr"])
    assert float(row["ssim_refined"]) != float(row["ssim"])
    # And the diagnostic, which is about the cameras and not about the stub: the refined camera is
    # shorter, so its image circle reaches further out and a UCM camera draws less of the circle it
    # is scored on. Both shares are real numbers from `render_mask`, not placeholders.
    assert 0.0 < float(row["circle_drawn_refined"]) < float(row["circle_drawn"]) <= 1.0
    summary = open(os.path.join(str(out_dir), "summary.txt"), encoding="utf-8").read()
    assert "cameras that cannot draw all of it" in summary
    assert (
        f"{'fisheye_150':<18}{float(row['circle_drawn']):>9.4f}"
        f"{float(row['circle_drawn_refined']):>15.4f}" in summary
    ), "the camera is named in the summary with the numbers the table carries"


def test_the_third_pass_builds_the_scene_with_the_refined_camera(tmp_path, monkeypatch):
    """What the rebuilt pass is handed, and that it is a pass and not a second rescoring.

    The column only means anything if the model really gets the refined camera to build with, so the
    intrinsics of the call are read off the model rather than inferred from the number that comes
    out. The stub answers a camera that reaches the image twice, once through the scene it builds
    and once through the render, so `psnr_rebuilt` and `psnr_refined` have to be different numbers;
    equal ones would be a rebuilt column that quietly re-ran the rescoring.
    """
    factor = 0.8
    monkeypatch.setattr(
        bench, "refine_prediction",
        lambda result, camera_model, config, **kwargs: (
            bench.predicted_camera(
                bench.refined_intrinsics(result.fxfycxcy, fake_outcome(factor, camera_model)),
                camera_model,
            )[0],
            fake_outcome(factor, camera_model, num_lines=5),
        ),
    )
    out_dir, model = run_benchmark(
        tmp_path, monkeypatch, extra=("--refine", "--cameras", "fisheye_150")
    )

    assert len(model.overrides) == 1, "one rebuilt pass per sample and test camera"
    assert len(model.seen) == 2, "two forward passes, the predicted camera and the refined one"
    override = model.overrides[0]
    predicted = torch.tensor([[FAKE_FX, FAKE_FX, 0.5, 0.5, 0.62]] * 4)
    assert override.shape == predicted.shape, "one row per view, the camera of the whole scene"
    assert torch.allclose(override[:, :2], predicted[:, :2] * factor, atol=1e-6)
    assert torch.equal(override[:, 2:], predicted[:, 2:]), "cx, cy and alpha do not move"
    # Normalised, the form the model predicts in, not the pixels the renderer is handed.
    assert float(override[0, 0]) < 1.0

    row = read_rows(out_dir)[0]
    assert float(row["psnr_rebuilt"]) != float(row["psnr_refined"]), "a pass, not a second rescoring"
    assert float(row["psnr_rebuilt"]) != float(row["psnr"])
    summary = open(os.path.join(str(out_dir), "summary.txt"), encoding="utf-8").read()
    assert "psnr_rebuilt" in summary and "d_rebuilt" in summary
    assert "mean psnr rebuilt with the refined camera" in summary
    assert "the scene built again with the refined camera" in summary, "its cost gets its own line"
    assert "d_rebuilt is the column that answers it" in summary


def test_the_third_pass_refuses_to_score_against_different_target_views():
    """A rebuilt pass that drew another view split would compare two different ground truths.

    The split is deterministic for an eval model, so this cannot happen quietly and it must not be
    allowed to happen silently either: the gain would then be the split rather than the camera.
    """
    images = torch.rand(4, 3, 8, 8)

    class Drifting:
        """Returns a different set of target views on the rebuilt pass than on the first one."""

        def __init__(self):
            self.calls = 0

        def __call__(self, batch, fxfycxcy_override=None):
            self.calls += 1
            target = batch["image"] if self.calls == 1 else batch["image"].flip(-1)
            return edict(render=target * 0.9, target_image=target,
                         fxfycxcy=torch.tensor([[0.3, 0.3, 0.5, 0.5]] * 4))

    model = Drifting()
    first = model({"image": images[None]})
    with pytest.raises(RuntimeError, match="different target views"):
        bench.rebuild_with_refined(
            model, first, fake_outcome(1.0, "pinhole"), None, images,
            torch.eye(4).repeat(4, 1, 1), torch.zeros(4, 2, dtype=torch.long), None,
            torch.device("cpu"), torch.float32, False,
        )


def test_both_scorings_of_a_sample_use_the_very_same_mask(tmp_path, monkeypatch):
    """Every scoring of a sample runs on one pixel set, the refined and the rebuilt one included.

    This is the decision the whole column rests on, so it is pinned at the only place it can be
    pinned: the mask that reaches `evaluate.image_metrics`. The scoring mask belongs to the TEST
    camera, the camera the target images were resampled into, and the refinement does not touch
    that camera, so both scorings see the same tensor. A mask that followed the rendering camera
    would let a wider refined camera drop the pixels it fills with background and win the
    comparison by scoring less, which is the trap `training/camera_refine.py` freezes its own pixel
    set against.
    """
    masks = []
    inner = evaluate.image_metrics

    def recording(pred, target, mask):
        masks.append(None if mask is None else mask.detach().clone())
        return inner(pred, target, mask)

    monkeypatch.setattr(evaluate, "image_metrics", recording)
    monkeypatch.setattr(
        bench, "refine_prediction",
        lambda result, camera_model, config, **kwargs: (
            160.0, fake_outcome(0.8, camera_model, num_lines=5)
        ),
    )
    out_dir, _ = run_benchmark(
        tmp_path, monkeypatch, extra=("--refine", "--cameras", "fisheye_150")
    )

    assert len(masks) == 3, "one scoring before the refinement, one after it, one rebuilt"
    assert all(mask is not None for mask in masks)
    assert torch.equal(masks[0], masks[1]) and torch.equal(masks[0], masks[2])
    # And it really is the mask of the test camera, not an all ones stand in that would agree with
    # itself just as happily: a 150 degree fisheye does not fill the corners of its frame.
    assert 0.0 < float(masks[0].mean()) < 1.0
    assert float(read_rows(out_dir)[0]["mask_fraction"]) == pytest.approx(float(masks[0].mean()))


def test_a_refinement_that_moves_nothing_reproduces_the_unrefined_scores(tmp_path, monkeypatch):
    """The harness half of the zero step control, and it is string equality on purpose.

    With a factor of one the refined camera IS the predicted camera, so the second render is the
    first render and the two pairs of columns have to carry the same characters. Anything that
    differed here would be a second render path rather than the same one, and the difference
    between `psnr` and `psnr_refined` on a real run would be partly that difference.
    """
    monkeypatch.setattr(
        bench, "refine_prediction",
        lambda result, camera_model, config, **kwargs: (
            bench.predicted_camera(result.fxfycxcy, camera_model)[0],
            fake_outcome(1.0, camera_model, num_lines=6),
        ),
    )
    out_dir, _ = run_benchmark(tmp_path, monkeypatch, extra=("--refine",))
    rows = read_rows(out_dir)
    assert len(rows) == 15
    for row in rows:
        assert row["psnr_refined"] == row["psnr"], row["camera"]
        assert row["ssim_refined"] == row["ssim"], row["camera"]
        assert row["fov_pred_refined"] == row["fov_pred_mean"], row["camera"]
        # The rebuilt pass too: a camera that did not move is the predicted camera, so building the
        # scene with it is building the scene the first pass built.
        assert row["psnr_rebuilt"] == row["psnr"], row["camera"]
        assert row["ssim_rebuilt"] == row["ssim"], row["camera"]


HORIZONTAL_CHAIN = np.array([[[480.0, 500.0], [500.0, 500.0], [520.0, 500.0]]], dtype=np.float32)
VERTICAL_CHAIN = np.array([[[500.0, 480.0], [500.0, 500.0], [500.0, 520.0]]], dtype=np.float32)
"""Two chains in SOURCE pixels that cannot be mistaken for one another once mapped into a view."""


def line_source_fixture(tmp_path, monkeypatch, size=32, frames_of_sample=(0, 2)):
    """A real dataset whose source lines are known per frame, so a gather can be read off them."""
    data = write_tartanair_tree(tmp_path / "data_lcam_fish", "lcam_fish", 6, FISH_SIZE)
    config = evaluate.load_config(CONFIG, [["training.num_views", str(len(frames_of_sample))]])
    dataset = bench.build_frame_source(config, data, "lcam_fish", 45)
    dataset.line_native_size = 0
    sample = bench.Sample(0, tuple(frames_of_sample))
    frames = [dataset._load_native_image(dataset.trajectories[0], i) for i in sample.frames]
    camera = AugCamera("fisheye", 150.0)
    images, valid, _, _ = remap_views(frames, camera, size, supersample=1)

    # A different chain per source frame, which is what makes a misaligned gather visible at all.
    chains = {sample.frames[0]: HORIZONTAL_CHAIN, sample.frames[1]: VERTICAL_CHAIN}
    monkeypatch.setattr(
        dataset, "_source_lines", lambda record, idx, frame, cache: (chains[idx], FISH_SIZE)
    )
    dataset.line_samples = HORIZONTAL_CHAIN.shape[1]
    dataset.line_min_length = 0.0
    return dataset, sample, frames, camera, images, valid[:1], chains, size


def test_the_refinement_lines_are_the_source_pixels_mapped_into_the_test_camera(tmp_path, monkeypatch):
    """The lines come from the sharp source frame, placed in the view by the analytic map.

    This is the whole worth of the measurement: lines read off the 256 pixel views the model sees
    carry an endpoint noise that is larger in angle than the signal, and
    `DEFAULT_LINE_NATIVE_SIZE` records that the residual then points AWAY from the true camera. A
    refinement fed from there would report that refinement does not help, whatever the truth is.
    So what is pinned here is that `source_lines` returns `map_fisheye_pixels` of real source
    pixels, and not something detected on a render.
    """
    from training.camera_augmentation import map_fisheye_pixels

    dataset, sample, frames, camera, images, valid, chains, size = line_source_fixture(
        tmp_path, monkeypatch
    )
    got = bench.source_lines(dataset, sample, frames, camera, images, valid, torch.tensor([0, 1]))
    assert got.shape == (2, dataset.line_max_count, HORIZONTAL_CHAIN.shape[1], 2)
    for view, index in enumerate(sample.frames):
        expected, imaged = map_fisheye_pixels(chains[index], camera, size)
        assert imaged.all(), "the constructed chain has to be inside this test camera"
        assert torch.allclose(got[view, 0], torch.from_numpy(expected[0]), atol=1e-5)


def test_the_lines_are_gathered_onto_the_input_views_and_not_sliced(tmp_path, monkeypatch):
    """A non contiguous input view set has to come back in ITS order, not in the frames' order.

    `training.random_split` is on in the shipped config, so the input views are a random subset of
    the sample. A prefix slice would pass every shape check and still hand the refinement the lines
    of one view against the images of another, which `tests/test_line_opt.py` calls the classic way
    to build a loss that looks plausible and teaches nothing. Hence a reversed index and a check on
    the content rather than on the shape.
    """
    from training.camera_augmentation import map_fisheye_pixels

    dataset, sample, frames, camera, images, valid, chains, size = line_source_fixture(
        tmp_path, monkeypatch
    )
    straight = bench.source_lines(dataset, sample, frames, camera, images, valid, torch.tensor([0, 1]))
    reversed_order = bench.source_lines(
        dataset, sample, frames, camera, images, valid, torch.tensor([1, 0])
    )
    assert not torch.allclose(straight[0, 0], straight[1, 0]), "the two frames must differ at all"
    assert torch.equal(reversed_order[0], straight[1])
    assert torch.equal(reversed_order[1], straight[0])

    # And against the map itself, so that the order is right and not merely self consistent.
    expected, _ = map_fisheye_pixels(chains[sample.frames[1]], camera, size)
    assert torch.allclose(reversed_order[0, 0], torch.from_numpy(expected[0]), atol=1e-5)

    # A single input view, which is the shape a prefix slice reproduces and the content it does not.
    only_second = bench.source_lines(
        dataset, sample, frames, camera, images, valid, torch.tensor([1])
    )
    assert only_second.shape[0] == 1
    assert torch.equal(only_second[0], straight[1])


def test_the_sharp_detection_cannot_be_undone_without_being_noticed(tmp_path, monkeypatch):
    """Both halves of "from the sharp source frames" are checked, not assumed.

    Dropping either setting in `main` leaves a run that detects at the loader's 512 pixel training
    compromise, or reads a cache built at one, while `summary.txt` goes on saying the lines came
    from the source frames. That is a silent change of what is being measured, so it is refused.
    """
    dataset, sample, frames, camera, images, valid, _, _ = line_source_fixture(tmp_path, monkeypatch)

    dataset.line_native_size = 512
    with pytest.raises(RuntimeError, match="resize it to 512"):
        bench.source_lines(dataset, sample, frames, camera, images, valid, torch.tensor([0, 1]))

    dataset.line_native_size = 0
    dataset.line_cache_dir = "/some/cache"
    with pytest.raises(RuntimeError, match="line cache is configured"):
        bench.source_lines(dataset, sample, frames, camera, images, valid, torch.tensor([0, 1]))


def test_the_source_detection_runs_once_per_frame_and_not_once_per_camera():
    """Fifteen test cameras see the same frames, and the detection does not depend on the camera."""
    seen = []

    def inner(record, frame_idx, frame, cache):
        seen.append(frame_idx)
        return np.zeros((1, 8, 2), dtype=np.float32), 1000

    record = SimpleNamespace(archive_path="a.zip", name="P000")
    cached = bench.SourceLineCache(inner)
    for _ in range(15):
        cached(record, 3, None, None)
        cached(record, 7, None, None)
    assert seen == [3, 7], "one detection per frame, whatever the camera"
    # A frame the cache cannot key on is passed through rather than silently shared.
    cached(record, None, None, None)
    cached(record, None, None, None)
    assert seen == [3, 7, None, None]


def test_samples_without_a_single_line_are_counted_and_not_hidden():
    """A refinement with no lines did not run, and an unchanged number must not read as a result."""
    camera = AugCamera("fisheye", 195.0)
    records = [
        dict(sample_record(190.0), fov_refined=193.0, refine_lines=11, refine_hit_limit=0),
        dict(sample_record(190.0), fov_refined=190.0, refine_lines=0, refine_hit_limit=0),
    ]
    row = bench.summarise_camera(camera, "fisheye_195", records)
    assert row["n_refine_lined"] == 1
    assert row["n_samples"] == 2
    assert bench.csv_fields([row]) == bench.CSV_FIELDS + bench.REFINE_FIELDS, "still two columns"
    assert "n_refine_lined" not in bench.CSV_FIELDS + bench.REFINE_FIELDS
    text = bench.summary_text([row], {"checkpoint": "none"}, None)
    assert "samples the refinement had lines on 1 of 2" in text
    assert "left at the prediction" in text
    assert "1 of 2" in text, "and per camera as well, not only as a total"


def test_samples_pinned_at_the_focal_length_limit_are_counted_too():
    """A focal length held at the trust region stopped there, it did not converge there.

    `DEFAULT_LOG_F_LIMIT` lets the focal length move by a factor e at most, which a narrow pinhole
    can run into. Without this count the table cannot tell a refinement that settled from one that
    is sitting against the boundary, and the two mean opposite things.
    """
    camera = AugCamera("pinhole", 60.0)
    records = [
        dict(sample_record(70.0), fov_refined=66.0, refine_lines=9, refine_hit_limit=1),
        dict(sample_record(70.0), fov_refined=61.0, refine_lines=9, refine_hit_limit=0),
    ]
    row = bench.summarise_camera(camera, "pinhole_060", records)
    assert row["n_refine_limited"] == 1
    text = bench.summary_text([row], {"checkpoint": "none"}, None)
    assert "at the limit" in text
    assert "samples that ended at the focal length trust region 1 of 2" in text


def test_a_refined_psnr_that_rests_on_fewer_samples_cannot_flatter_itself():
    """The gain made of dropped samples, which is the way this column can lie and look healthy.

    `_mean` drops the unusable samples of each column on its own, so a camera whose second render
    fails on most of its samples would average `psnr_refined` over the one that survived and show a
    gain against a `psnr` averaged over all of them. Constructed to the measured case: 17.33 over
    three samples against 26.50 over one, a gain of 9.2 dB out of nothing at all. The row has to
    carry the count as a column and has to come back from `unstable_rows`, naming itself.
    """
    camera = AugCamera("ucm", 190.0, 0.8)
    records = [
        dict(sample_record(188.0, psnr=12.0), fov_refined=189.0, psnr_refined=26.5,
             ssim_refined=0.9, circle_drawn=0.97, circle_drawn_refined=0.91,
             psnr_rebuilt=27.0, ssim_rebuilt=0.91),
        dict(sample_record(188.0, psnr=20.0), fov_refined=189.0, psnr_refined=float("nan"),
             ssim_refined=float("nan"), circle_drawn=0.97, circle_drawn_refined=0.91,
             psnr_rebuilt=21.0, ssim_rebuilt=0.85),
        dict(sample_record(188.0, psnr=20.0), fov_refined=189.0, psnr_refined=float("inf"),
             ssim_refined=float("nan"), circle_drawn=0.97, circle_drawn_refined=0.91,
             psnr_rebuilt=21.0, ssim_rebuilt=0.85),
    ]
    row = bench.summarise_camera(camera, "ucm_190_a080", records)
    assert row["n_finite_psnr"] == 3 and row["n_finite_psnr_refined"] == 1
    # The rebuilt column is healthy on this row on purpose: the warning has to name the column that
    # actually lost samples, not every refined column at once.
    assert row["n_finite_psnr_rebuilt"] == 3
    assert float(row["psnr"]) == pytest.approx(17.3333, abs=1e-3)
    assert float(row["psnr_refined"]) == pytest.approx(26.5)
    assert float(row["psnr_refined"]) - float(row["psnr"]) > 9.0, "the flattering gain is there"

    assert bench.unstable_rows([row]) == [row], "and the row is now reported as unstable"
    text = bench.summary_text([row], {"checkpoint": "none"}, None)
    assert "WARNING" in text
    assert "psnr after the refinement 1 of 3" in text, "named per row, not only as a run total"
    assert "n_finite_psnr_refined" in text

    # And the count is in the file a reader parses, not only in the text a reader skims.
    assert "n_finite_psnr_refined" in bench.csv_fields([row])

    # The control: the same row with all three refined samples usable is not unstable at all.
    healthy = bench.summarise_camera(
        camera, "ucm_190_a080",
        [dict(r, psnr_refined=26.5, ssim_refined=0.9) for r in records],
    )
    assert healthy["n_finite_psnr_refined"] == 3
    assert bench.unstable_rows([healthy]) == []

    # And the same hazard one pass further on: the rebuilt column is a whole forward pass at the
    # refined camera, so it can lose samples the other two kept, and a mean over the survivors
    # would be the same lie. `unstable_rows` has to catch it from this column alone.
    rebuilt_only = bench.summarise_camera(
        camera, "ucm_190_a080",
        [dict(r, psnr_refined=26.5, ssim_refined=0.9) for r in records[:1]]
        + [dict(r, psnr_refined=26.5, ssim_refined=0.9, psnr_rebuilt=float("nan"))
           for r in records[1:]],
    )
    assert rebuilt_only["n_finite_psnr_refined"] == 3 and rebuilt_only["n_finite_psnr_rebuilt"] == 1
    assert bench.unstable_rows([rebuilt_only]) == [rebuilt_only]
    assert "psnr rebuilt 1 of 3" in bench.summary_text([rebuilt_only], {"checkpoint": "none"}, None)


def test_the_drawable_share_of_the_circle_is_measured_and_not_assumed():
    """The diagnostic: how much of the scored circle a rendering camera can draw at all.

    A pinhole draws all of it whatever its focal length, which is what makes a number below one
    meaningful on the wide cameras. An equidistant fisheye whose focal length is short enough
    pushes the circle past the 90 degrees the renderer stops at, and then part of what it is scored
    on is background it cannot reach, which is a cost of that camera and not a fault of the mask.
    """
    size = 64
    centre = [size / 2.0, size / 2.0]
    pinhole = torch.tensor([[12.0, 12.0] + centre])
    assert bench.drawable_circle_share(pinhole, size, size, "pinhole", False) == pytest.approx(1.0)

    # theta at the rim of the circle is (w / 2) / f for an equidistant fisheye, so a focal length
    # below w / pi puts the rim past 90 degrees off axis.
    wide = torch.tensor([[12.0, 12.0] + centre])
    narrow = torch.tensor([[40.0, 40.0] + centre])
    assert 12.0 < size / math.pi < 40.0
    assert bench.drawable_circle_share(narrow, size, size, "fisheye", False) == pytest.approx(1.0)
    partial = bench.drawable_circle_share(wide, size, size, "fisheye", False)
    assert 0.0 < partial < 1.0, "the rim of the circle is outside what this camera can draw"
    # And with the renderer that really fills the image, the very same camera draws all of it.
    assert bench.drawable_circle_share(wide, size, size, "fisheye", True) == pytest.approx(1.0)


def test_a_count_the_run_did_not_record_is_reported_as_unknown():
    """The coverage block must never flatter itself by assuming the full sample count."""
    camera = AugCamera("fisheye", 195.0)
    row = bench.summarise_camera(camera, "fisheye_195", [dict(sample_record(190.0), fov_refined=193.0)])
    row.pop("n_refine_lined")
    row.pop("n_refine_limited")
    assert bench._count(row, "n_refine_lined") == "?"
    assert bench._total([row], "n_refine_limited") == "?"
    text = bench.summary_text([row], {"checkpoint": "none"}, None)
    assert "samples the refinement had lines on ? of 1" in text
    # Both coverage counts of the refinement, unknown and never silently full. Named one by one
    # rather than by the absence of "1 of 1" anywhere, because the block now also carries counts
    # the run really did record and those may say 1 of 1 with every right to.
    assert "samples that ended at the focal length trust region ? of 1" in text


def test_a_refinement_without_cuda_says_why_instead_of_failing_inside_the_renderer():
    result = edict(fxfycxcy=torch.zeros(4, 4), image=torch.zeros(1, 4, 3, 8, 8))
    with pytest.raises(RuntimeError, match="CUDA only"):
        bench.refine_prediction(result, "pinhole", edict(), steps=0, image_weight=0.0)


def test_the_refinement_settings_reach_the_refinement_and_the_report(tmp_path, monkeypatch):
    """Every knob of `--refine` arrives, and the header states what was really done, not what was asked.

    The detection resolution in particular is read back from the detections themselves: a report
    that says "the source frames" while a setting quietly moved the detection to 512 pixels would
    be the one sentence a reader of this table relies on and the one that is wrong.
    """
    seen = {}

    def fake_refine(result, camera_model, config, **kwargs):
        seen.update(kwargs)
        fov, _ = bench.predicted_camera(result.fxfycxcy, camera_model)
        return fov, fake_outcome(1.0, camera_model, num_lines=4, hit_focal_limit=True)

    monkeypatch.setattr(bench, "refine_prediction", fake_refine)
    out_dir, _ = run_benchmark(
        tmp_path, monkeypatch,
        extra=("--refine", "--refine-steps", "7", "--refine-image-weight", "0.25",
               "--refine-log-f-limit", "0.5", "--cameras", "fisheye_150"),
    )
    assert seen["steps"] == 7
    assert seen["image_weight"] == pytest.approx(0.25)
    assert seen["log_f_limit"] == pytest.approx(0.5)
    assert seen["line_pixels"] is not None, "the remap set feeds its own lines in"

    summary = open(os.path.join(str(out_dir), "summary.txt"), encoding="utf-8").read()
    assert "7 steps, image weight 0.25, focal length limit 0.5" in summary
    assert f"lines from the source frames at {FISH_SIZE} px" in summary
    assert "samples that ended at the focal length trust region 1 of 1" in summary
    # What drew the images, which decides what psnr means on a camera wider than 180 degrees.
    assert "renderer gsplat, geer_tile_mode pbf" in summary
    assert "beyond_90_deg no, cut at 90 degrees off axis" in summary


def test_a_line_cache_from_training_does_not_reach_the_refinement(tmp_path, monkeypatch):
    """A run config that carries a training line cache must not quietly supply the lines.

    The cache holds what was detected at the training resolution, and reading it would undo the
    full resolution detection without changing a word of the report. `main` therefore clears the
    setting; if it stopped doing so, `source_lines` would refuse and this run would fail.
    """
    monkeypatch.setattr(
        bench, "refine_prediction", lambda *a, **k: (180.0, fake_outcome(1.0, num_lines=3))
    )
    out_dir, _ = run_benchmark(
        tmp_path, monkeypatch,
        extra=("--refine", "--cameras", "fisheye_150", "-s", "dataset.line_cache_dir", "/no/such/cache"),
    )
    assert float(read_rows(out_dir)[0]["fov_pred_refined"]) == pytest.approx(180.0)


def test_the_front_set_says_that_its_lines_are_not_the_real_ones(tmp_path, monkeypatch):
    """There is no sharp source frame to map from there, so a result is not a verdict."""

    def fake_refine(result, camera_model, config, **kwargs):
        assert kwargs["line_pixels"] is None, "nothing to hand in without a source frame"
        fov, _ = bench.predicted_camera(result.fxfycxcy, camera_model)
        return fov, fake_outcome(1.0, camera_model, num_lines=2)

    monkeypatch.setattr(bench, "refine_prediction", fake_refine)
    out_dir, _ = run_benchmark(
        tmp_path, monkeypatch, camera_model="pinhole", camera_set="front", extra=("--refine",)
    )
    summary = open(os.path.join(str(out_dir), "summary.txt"), encoding="utf-8").read()
    assert "renders of the input views, so a result here is not a verdict" in summary


def refine_config(scene):
    """The handful of config keys `refine_scene` reads, as the run that produced a scene had them."""
    return edict(
        model=edict(
            gaussians=edict(sh_degree=int(scene.sh_degree)),
            near_plane=float(scene.near_plane),
            geer_tile_mode=str(scene.tile_mode),
        )
    )


def fake_result(scene, factor=1.0):
    """One forward pass, as the benchmark receives it, predicting `scene`'s camera times `factor`.

    The intrinsics are normalised by the image size, which is the form the model predicts them in and
    which `refine_scene` has to scale back to pixels. The target views are the scene's own views
    here, with their camera in PIXELS, which is the form `ERayZer.forward` leaves `fxfycxcy_target`
    in and the form `rescore_refined` renders them from.
    """
    height, width = scene.image_hw
    views = scene.c2w.shape[0]
    normalised = scene.fxfycxcy.clone()
    normalised[:, 0] = normalised[:, 0] * factor / width
    normalised[:, 1] = normalised[:, 1] * factor / height
    normalised[:, 2] = normalised[:, 2] / width
    normalised[:, 3] = normalised[:, 3] / height
    predicted_px = scene.fxfycxcy.clone()
    predicted_px[:, 0] = predicted_px[:, 0] * factor
    predicted_px[:, 1] = predicted_px[:, 1] * factor
    cloud = SimpleNamespace(
        _xyz=scene.xyz, get_features=scene.features, _scaling=scene.scaling,
        _rotation=scene.rotation, _opacity=scene.opacity,
    )
    return edict(
        gaussians=[cloud],
        image=scene.images[None],
        target_image=scene.images[None],
        c2w_input=scene.c2w[None],
        c2w_target=scene.c2w[None],
        fxfycxcy_input=normalised[None],
        fxfycxcy_target=predicted_px[None],
        fxfycxcy=normalised.clone(),
        input_idx=torch.arange(views, device=scene.device)[None],
        target_idx=torch.arange(views, device=scene.device)[None],
    )


@needs_cuda
def test_a_refinement_of_zero_steps_reports_the_prediction_unchanged():
    """The null operation, and it has to be exact rather than close.

    `--refine-steps 0` is the control a measurement of the refinement is read against, so the refined
    column has to carry the very float the unrefined one carries, not a number that agrees to four
    decimals. It does because the refinement is applied as a factor on the predicted focal length,
    and that factor is exactly one when nothing moved.
    """
    from test_line_infra import synthetic_line_pixels
    from test_line_opt import padded, tiny_scene

    scene = tiny_scene(views=2, size=32, camera_model="fisheye")
    result = fake_result(scene, factor=1.3)
    # The lines of the views, handed in as `source_lines` hands them in on a real run.
    lines = torch.stack([
        padded(synthetic_line_pixels(scene.fxfycxcy[0].double().cpu(), "fisheye"))
        for _ in range(scene.c2w.shape[0])
    ])
    before, _ = bench.predicted_camera(result.fxfycxcy, "fisheye")
    after, outcome = bench.refine_prediction(
        result, "fisheye", refine_config(scene), steps=0, image_weight=0.0, line_pixels=lines
    )
    assert outcome.num_lines > 0, "the lines handed in have to be the ones it used"
    assert after == before, "a refinement of zero steps may not move the reported camera at all"
    assert len(outcome.history) == 1


def circle_mask(scene):
    """The scoring mask of a tiny scene, the circle spanning its width, [1, 1, h, w]."""
    height, width = scene.image_hw
    return evaluate.image_circle_disc(scene.fxfycxcy[:1].float().cpu(), height, width).to(scene.device)


def render_target_views(scene, renderer, fxfycxcy):
    """The target views as `ERayZer.forward` renders them, [1, v, 3, h, w] clamped into 0..1."""
    from training.camera_refine import render_views

    height, width = scene.image_hw
    with torch.no_grad():
        return render_views(scene, renderer, fxfycxcy, height, width)[None].float().clamp(0, 1)


@needs_cuda
def test_a_refinement_of_zero_steps_scores_the_very_same_image():
    """The sharpest proof that the second render path is the first one: the scores are equal floats.

    `rescore_refined` renders the target views again, through the renderer, with the camera the
    refinement came back with. After zero steps that camera is the predicted camera bit for bit, so
    the image is the first image bit for bit and psnr and ssim are the same floats, not numbers
    that agree to four decimals. If the second path configured its own renderer, cast something
    differently or slipped in a mask of its own, this is where it would show.
    """
    from training.camera_refine import renderer_for
    from test_line_infra import synthetic_line_pixels
    from test_line_opt import padded, tiny_scene

    scene = tiny_scene(views=2, size=32, camera_model="fisheye")
    result = fake_result(scene, factor=1.3)
    lines = torch.stack([
        padded(synthetic_line_pixels(scene.fxfycxcy[0].double().cpu(), "fisheye"))
        for _ in range(scene.c2w.shape[0])
    ])
    renderer = renderer_for(scene)
    mask = circle_mask(scene)

    first = render_target_views(scene, renderer, result.fxfycxcy_target[0])
    before = bench.image_scores(first, result.target_image.float(), mask)

    _, outcome = bench.refine_prediction(
        result, "fisheye", refine_config(scene), steps=0, image_weight=0.0, line_pixels=lines
    )
    assert torch.equal(
        bench.refined_intrinsics(result.fxfycxcy_target, outcome), result.fxfycxcy_target.float()
    ), "a refinement of zero steps may not move a single bit of the camera"

    after = bench.rescore_refined(result, renderer, outcome, mask, "fisheye", True)
    assert after["psnr_refined"] == before["psnr"]
    assert after["ssim_refined"] == before["ssim"]
    # The diagnostic follows the same camera, so after zero steps it cannot have moved either.
    assert after["circle_drawn_refined"] == after["circle_drawn"]
    # The negative control, so that the equality above is not the equality of two constants: the
    # same scoring at a camera that really moved is a different number.
    moved = bench.rescore_refined(result, renderer, fake_outcome(0.8, "fisheye"), mask, "fisheye", True)
    assert moved["psnr_refined"] != before["psnr"]


@needs_cuda
def test_the_rescoring_rises_when_a_deliberately_wrong_camera_is_pulled_back():
    """A camera that is corrected renders the target views better, measured end to end.

    The images are rendered at the true camera and the prediction is a focal length twenty percent
    too long, so the scene and the camera disagree and the refinement really has somewhere to go.
    This is the outcome the benchmark asks about on real data, where the answer is open because the
    Gaussians are pixel aligned under the predicted camera; here the Gaussians are not aligned to
    anything, so a correction has to pay off in the image and the harness has to show it doing so.
    """
    from training.camera_refine import renderer_for
    from test_line_opt import tiny_scene

    scene = tiny_scene(views=3, size=64, fov_deg=150.0, camera_model="fisheye")
    result = fake_result(scene, factor=1.2)
    renderer = renderer_for(scene)
    mask = circle_mask(scene)

    first = render_target_views(scene, renderer, result.fxfycxcy_target[0])
    before = bench.image_scores(first, result.target_image.float(), mask)
    fov_before, _ = bench.predicted_camera(result.fxfycxcy, "fisheye")

    fov_after, outcome = bench.refine_prediction(
        result, "fisheye", refine_config(scene), steps=150, image_weight=1.0, detect_size=0
    )
    after = bench.rescore_refined(result, renderer, outcome, mask, "fisheye", True)
    assert abs(fov_after - 150.0) < abs(fov_before - 150.0) / 2.0, "the camera has to get better"
    assert after["psnr_refined"] > before["psnr"] + 1.0, f"{before['psnr']} -> {after['psnr_refined']}"
    assert after["ssim_refined"] > before["ssim"]


@needs_cuda
def test_the_focal_length_trust_region_is_passed_on_and_reported():
    """A refinement stopped at the boundary has to come back saying so.

    With the limit left at its default this perturbation is nowhere near it, and with a tight one
    the very same run ends pinned. The flag is the only thing that tells the two apart in the
    report, so the benchmark has to hand the setting down and read the flag back.
    """
    from test_line_opt import tiny_scene

    scene = tiny_scene(views=2, size=32, camera_model="fisheye")
    result = fake_result(scene, factor=1.3)
    _, loose = bench.refine_prediction(
        result, "fisheye", refine_config(scene), steps=20, image_weight=1.0, detect_size=0
    )
    assert not loose.hit_focal_limit, "a factor 1.3 is far inside the default trust region"
    _, tight = bench.refine_prediction(
        result, "fisheye", refine_config(scene), steps=20, image_weight=1.0, detect_size=0,
        log_f_limit=0.01,
    )
    assert tight.hit_focal_limit, "the tight limit has to be reached and reported"
    assert "trust region" in tight.summary()


@needs_cuda
def test_the_refinement_pulls_a_deliberately_wrong_camera_back():
    """A constructed scene whose predicted camera is far off gets measurably closer to the truth.

    The images are rendered at the true camera and the prediction is a focal length twenty percent
    too long, so nothing here is pixel aligned and the photometric term really does pin the camera
    down. That is the regime `scripts/refine_camera.py` reports as the one refinement is good at.
    """
    from test_line_opt import tiny_scene

    scene = tiny_scene(views=3, size=64, fov_deg=150.0, camera_model="fisheye")
    result = fake_result(scene, factor=1.2)
    before, _ = bench.predicted_camera(result.fxfycxcy, "fisheye")
    after, _ = bench.refine_prediction(
        result, "fisheye", refine_config(scene), steps=150, image_weight=1.0, detect_size=0
    )
    assert abs(before - 150.0) > 10.0, "the starting point has to be wrong for this to measure anything"
    assert abs(after - 150.0) < abs(before - 150.0) / 2.0, f"{before} -> {after}, true 150"


# --- the command line refuses to do something meaningless --------------------------------------------


def test_a_missing_checkpoint_is_reported(tmp_path):
    with pytest.raises(FileNotFoundError, match="no checkpoint at"):
        bench.load_model(edict({"model": {}}), str(tmp_path / "nothing.pt"), torch.device("cpu"))


def test_missing_data_is_reported():
    with pytest.raises(FileNotFoundError, match="no TartanAir data at"):
        bench.build_frame_source(edict({"dataset": {}, "training": {}}), "/no/such/archive.zip", "lcam_fish", 45)


def test_a_missing_config_is_reported(tmp_path):
    with pytest.raises(FileNotFoundError, match="no config at"):
        bench.main(["--config", str(tmp_path / "nope.yaml"), "--checkpoint", "x", "--data", "y",
                    "--out-dir", str(tmp_path)])


def test_the_remap_set_refuses_a_pinhole_source(tmp_path):
    with pytest.raises(ValueError, match="has to be a fisheye camera"):
        bench.main(["--config", CONFIG, "--checkpoint", CONFIG, "--data", str(tmp_path),
                    "--out-dir", str(tmp_path), "--source-camera", "lcam_front"])


def test_an_unknown_camera_name_is_reported(tmp_path):
    with pytest.raises(ValueError, match="unknown camera names"):
        bench.main(["--config", CONFIG, "--checkpoint", CONFIG, "--data", str(tmp_path),
                    "--out-dir", str(tmp_path), "--cameras", "ucm_200_a062"])


def test_an_unknown_baseline_csv_is_reported(tmp_path):
    with pytest.raises(FileNotFoundError, match="baseline-csv"):
        bench.summary_text([], {}, str(tmp_path / "missing.csv"))
