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
    true_alpha,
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


OLD_CSV_FIELDS = [
    "camera", "camera_model", "fov_true", "fov_pred_mean", "fov_pred_std", "fov_err", "fov_pass",
    "alpha_true", "alpha_pred_mean", "alpha_pred_std", "alpha_err",
    "psnr", "ssim", "mse", "mask_fraction", "RPA@5", "RPA@15", "RPA@30", "n_samples",
    "n_finite_fov", "n_finite_psnr",
]
"""The schema every `cameras.csv` in the log of this project was written with.

Written out here rather than sliced off `CSV_FIELDS`, because the point of the list is to be the
record that does not move when `CSV_FIELDS` does: a column appended to the schema has to appear
BEHIND these twenty one, in this order, or every number the log quotes stops being reproducible.
"""

OLD_FLOAT_FORMAT = {
    "fov_true": "{:.4f}", "fov_pred_mean": "{:.4f}", "fov_pred_std": "{:.4f}", "fov_err": "{:.4f}",
    "alpha_true": "{:.6f}", "alpha_pred_mean": "{:.6f}", "alpha_pred_std": "{:.6f}",
    "alpha_err": "{:.6f}", "psnr": "{:.4f}", "ssim": "{:.6f}", "mse": "{:.8f}",
    "mask_fraction": "{:.6f}", "RPA@5": "{:.6f}", "RPA@15": "{:.6f}", "RPA@30": "{:.6f}",
}
"""The precision those twenty one columns have always been written with.

The names staying put is half of a reproducible file; the digits are the other half. A column
reformatted from four decimals to five reads the same to a person and breaks every diff of a run
against the numbers already in the log, and nothing else in this suite would notice.
"""

PER_VIEW_FIELDS = [
    "fov_pred_mean_per_view", "fov_err_per_view", "fov_view_spread", "alpha_view_spread",
]
"""The columns the per view reading of the predicted camera added, see `predicted_camera_per_view`."""


def test_the_csv_schema_is_the_documented_one(tmp_path):
    assert bench.CSV_FIELDS[: len(OLD_CSV_FIELDS)] == OLD_CSV_FIELDS, (
        "the columns the log of this project quotes have to stay where they were, in this order"
    )
    assert bench.CSV_FIELDS[len(OLD_CSV_FIELDS):] == PER_VIEW_FIELDS, (
        "the per view reading is appended behind them and nowhere else"
    )
    assert {key: bench.FLOAT_FORMAT[key] for key in OLD_FLOAT_FORMAT} == OLD_FLOAT_FORMAT, (
        "a column of the old schema changed precision, so its numbers stop matching the log"
    )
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


# --- the two readings of the predicted field of view ----------------------------------------------
#
# The model predicts alpha (and beta) per view now. `fov_err` averages the PARAMETERS over the views
# of a sample and converts the mean once, which is what every number in the log of this project was
# produced with and what stays; `fov_err_per_view` converts every view and averages the fields of
# view. The two are one number while the views share a camera and part once they do not, because
# `camera_theta` is a strongly curved function of alpha. Both are written so that a shift in the
# table of a per view checkpoint can be told apart from a shift made by the reduction.


def view_intrinsics(alphas, fx=0.32, camera_model="ucm"):
    """Predicted intrinsics [v, d] of one sample, one alpha per view."""
    width = {"ucm": 5, "eucm": 6}[camera_model] if camera_model in ("ucm", "eucm") else 4
    rows = [([fx, fx, 0.5, 0.5, float(alpha), 1.0])[:width] for alpha in alphas]
    return torch.tensor(rows, dtype=torch.float32)


def test_the_spread_is_the_one_training_logs_and_not_a_second_definition():
    """`train.view_spread` itself, so a spread here and a `camera/*_spread` in wandb are one number.

    Reimplementing it would be three lines and would be free to drift: a biased standard deviation
    here against an unbiased one there, or a single view reported as zero disagreement instead of as
    no measurement at all. Pinned as identity because that is the claim.
    """
    import train

    assert bench.view_spread is train.view_spread


def test_the_two_readings_are_one_number_while_the_views_share_a_camera():
    """The condition the whole old schema rests on, stated as a test rather than assumed."""
    shared = view_intrinsics([0.62] * 4)
    fov, alpha = bench.predicted_camera(shared, "ucm")
    per_view = bench.predicted_camera_per_view(shared, "ucm")

    assert per_view["fov_pred_per_view"] == pytest.approx(fov, abs=1e-6)
    assert per_view["fov_view_spread"] == pytest.approx(0.0, abs=1e-9)
    assert per_view["alpha_view_spread"] == pytest.approx(0.0, abs=1e-9)
    assert alpha == pytest.approx(0.62, abs=1e-6)


def test_the_two_readings_part_once_alpha_differs_between_the_views():
    """The measurement this pair exists for, on a model whose per view alpha is pulled apart.

    The gap is a property of the reduction alone: the views are symmetric about 0.62 in both cases,
    so the parameter mean does not move a bit and `fov_err` reports the very same camera, while the
    mean of the per view fields of view walks away from it and does so faster the wider the spread.
    A single number would hide exactly that, which is how a per view checkpoint can be read as
    several degrees biased when nothing about it is.
    """
    shared = bench.predicted_camera(view_intrinsics([0.62, 0.62]), "ucm")[0]
    gaps = []
    for half_width in (0.05, 0.10):
        pulled = view_intrinsics([0.62 - half_width, 0.62 + half_width])
        averaged, alpha = bench.predicted_camera(pulled, "ucm")
        per_view = bench.predicted_camera_per_view(pulled, "ucm")
        # The parameters are symmetric, so the reading that averages them first cannot react at all.
        assert averaged == pytest.approx(shared, abs=1e-4)
        assert alpha == pytest.approx(0.62, abs=1e-6)
        # The reading that converts first does, and it is the only one that does.
        assert per_view["fov_pred_per_view"] > averaged + 1.0
        assert per_view["alpha_view_spread"] == pytest.approx(
            float(torch.tensor([0.62 - half_width, 0.62 + half_width]).std()), abs=1e-6
        )
        assert per_view["fov_view_spread"] > 1.0
        gaps.append(per_view["fov_pred_per_view"] - averaged)
    assert gaps[1] > gaps[0] > 0.0, "a wider spread has to move the two readings further apart"
    # The size of it at the operating point of this project, so a refactor that quietly linearised
    # the conversion would be caught by the number and not only by the sign.
    assert gaps[0] == pytest.approx(3.14, abs=0.2)
    assert gaps[1] == pytest.approx(24.46, abs=0.5)


def test_a_camera_model_without_alpha_reports_no_alpha_spread():
    """A pinhole checkpoint has nothing to spread, and None is not the same claim as zero."""
    per_view = bench.predicted_camera_per_view(view_intrinsics([0.0] * 3, camera_model="pinhole"),
                                               "pinhole")
    assert per_view["alpha_view_spread"] is None
    assert per_view["fov_view_spread"] == pytest.approx(0.0, abs=1e-9)


def test_a_single_view_has_no_spread_to_report():
    """One view is no disagreement to measure, which `train.view_spread` answers with None."""
    per_view = bench.predicted_camera_per_view(view_intrinsics([0.62]), "ucm")
    assert per_view["fov_view_spread"] is None and per_view["alpha_view_spread"] is None
    assert per_view["fov_pred_per_view"] == pytest.approx(
        bench.predicted_camera(view_intrinsics([0.62]), "ucm")[0], abs=1e-6
    )


def test_both_readings_refuse_a_checkpoint_without_the_extra_intrinsics():
    """One check for the two, so neither can be fed four columns while the other refuses them."""
    four = torch.tensor([[0.3, 0.3, 0.5, 0.5]], dtype=torch.float32)
    with pytest.raises(ValueError, match="the ucm camera model needs 5"):
        bench.predicted_camera(four, "ucm")
    with pytest.raises(ValueError, match="the ucm camera model needs 5"):
        bench.predicted_camera_per_view(four, "ucm")


def per_view_record(fov_pred, fov_per_view, fov_spread, alpha_spread, alpha_pred=0.62):
    return {"mse": 0.01, "psnr": 20.0, "ssim": 0.8, "mask_fraction": 0.7,
            "fov_pred": fov_pred, "alpha_pred": alpha_pred,
            "fov_pred_per_view": fov_per_view, "fov_view_spread": fov_spread,
            "alpha_view_spread": alpha_spread,
            "RPA@5": 0.5, "RPA@15": 0.75, "RPA@30": 1.0}


def test_the_spread_over_the_views_is_not_the_scatter_over_the_samples():
    """The confusion the column names exist to prevent, measured from both sides.

    `fov_pred_std` and `alpha_pred_std` are the scatter of the per SAMPLE numbers over the samples
    of a test camera. `fov_view_spread` and `alpha_view_spread` are the disagreement between the
    VIEWS inside a sample, averaged over the samples. They are independent: a one camera per scene
    model can have a large scatter and no spread, and a per view model can have a large spread and
    no scatter at all. Each case is built here so that a column swapped for the other one fails.
    """
    camera = AugCamera("ucm", 160.0, 0.62)

    scattered = bench.summarise_camera(camera, "ucm_160_a062", [
        per_view_record(150.0, 150.0, 0.0, 0.0),
        per_view_record(170.0, 170.0, 0.0, 0.0),
    ])
    assert scattered["fov_pred_std"] == pytest.approx(10.0), "the samples disagree"
    assert scattered["fov_view_spread"] == pytest.approx(0.0), "their views do not"
    assert scattered["alpha_view_spread"] == pytest.approx(0.0)

    spread = bench.summarise_camera(camera, "ucm_160_a062", [
        per_view_record(160.0, 168.0, 12.0, 0.07),
        per_view_record(160.0, 168.0, 12.0, 0.07),
    ])
    assert spread["fov_pred_std"] == pytest.approx(0.0), "the samples agree"
    assert spread["fov_view_spread"] == pytest.approx(12.0), "their views do not"
    assert spread["alpha_view_spread"] == pytest.approx(0.07)
    # And the pair of error columns, which is the point of carrying the spread at all.
    assert spread["fov_err"] == pytest.approx(0.0)
    assert spread["fov_err_per_view"] == pytest.approx(8.0)


def test_the_per_view_error_is_the_mean_of_the_per_sample_errors():
    """The same reduction `fov_err` uses, so the two columns are subtractable."""
    camera = AugCamera("ucm", 160.0, 0.62)
    row = bench.summarise_camera(camera, "ucm_160_a062", [
        per_view_record(158.0, 150.0, 5.0, 0.03),
        per_view_record(164.0, 174.0, 5.0, 0.03),
    ])
    assert row["fov_pred_mean_per_view"] == pytest.approx(162.0)
    assert row["fov_err_per_view"] == pytest.approx(12.0), "mean of |150-160| and |174-160|"
    assert row["fov_err"] == pytest.approx(3.0), "and the old column is untouched by all of it"


def test_the_summary_names_both_readings_and_says_which_is_which():
    """The file people read has to carry the distinction, not only the source."""
    camera = AugCamera("ucm", 160.0, 0.62)
    row = bench.summarise_camera(camera, "ucm_160_a062",
                                 [per_view_record(160.0, 168.0, 12.0, 0.07)])
    text = bench.summary_text([row], {"checkpoint": "none"}, None)
    assert "fov_err_per_view" in text and "fov_view_spread" in text
    assert "alpha_view_spread" in text
    assert "averages the parameters over the views and converts once" in text
    assert "not fov_pred_std and alpha_pred_std, which are the scatter over the samples" in text
    assert "mean field of view error per view over 1 cameras 8.00 deg" in text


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

    def __init__(self, camera_model, views, alpha_spread=0.0):
        self.camera_model = camera_model
        self.views = views
        # How far the stub pulls alpha apart between the views of a sample, symmetrically about the
        # scene value, so the mean over the views does not move and only a reading that converts
        # every view separately can see it. Zero is the one camera per scene stub this file was
        # written with, and at zero every tensor it returns is the one it returned before.
        self.alpha_spread = float(alpha_spread)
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
        # One row per view. Identical rows unless the stub was asked for a camera per view, in which
        # case alpha is spread symmetrically about the scene value, exactly the shape the per view
        # alpha head produces: the mean over the views is unchanged, so `fov_err` cannot react and
        # `fov_err_per_view` is the only column that can. The override path is left alone, because
        # the refinement hands back one camera for the whole scene.
        rows = [list(row) for _ in range(b * v)]
        if self.alpha_spread and fxfycxcy_override is None and len(row) > 4 and b * v > 1:
            offsets = torch.linspace(-1.0, 1.0, b * v, dtype=torch.float32).tolist()
            rows = [r[:4] + [r[4] + offset * self.alpha_spread] + r[5:]
                    for r, offset in zip(rows, offsets)]
        # The same cameras in pixels, which is the form the real model hands to its renderer.
        rows_px = [[value * size for value in r[:4]] + list(r[4:]) for r in rows]
        self.last_render = (images * 0.9 * factor).clamp(0, 1)
        self.last_fx_px = rows_px[0][0]
        cloud = SimpleNamespace(
            _xyz=torch.zeros(2, 3), get_features=torch.zeros(2, 16, 3), _scaling=torch.zeros(2, 3),
            _rotation=torch.zeros(2, 4), _opacity=torch.zeros(2, 1),
        )
        return edict(
            render=self.last_render,
            target_image=images,
            fxfycxcy=torch.tensor(rows, dtype=torch.float32, device=images.device),
            c2w=batch["c2w"].clone(),
            # Every view is an input view here, and every view is a target view too. The real model
            # draws a subset and the harness reads this field to gather the lines of a refinement
            # onto it.
            input_idx=torch.arange(v, device=images.device)[None],
            target_idx=torch.arange(v, device=images.device)[None],
            c2w_target=batch["c2w"].clone(),
            fxfycxcy_target=torch.tensor([rows_px[:v]], dtype=torch.float32, device=images.device),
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


def run_benchmark(tmp_path, monkeypatch, camera_model="ucm", camera_set="remap", extra=(),
                  alpha_spread=0.0, model_factory=None):
    views = 4
    size = 32
    source = "lcam_fish" if camera_set == "remap" else "lcam_front"
    data = write_tartanair_tree(tmp_path / f"data_{source}", source, 6, FISH_SIZE if camera_set == "remap" else 64)
    out_dir = tmp_path / f"out_{camera_model}_{camera_set}_{len(list(tmp_path.iterdir()))}"
    holder = {}

    def fake_build_model(config, device, rank):
        # `model_factory` is how a test puts a different stub in, with the camera model the config
        # really carries and the view count the run really uses; without one this is the stub every
        # test in this file was written against, built exactly as it was.
        model_camera = str(config.model.get("camera_model", "pinhole"))
        holder["model"] = (
            FakeModel(model_camera, views, alpha_spread=alpha_spread) if model_factory is None
            else model_factory(model_camera, views)
        )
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

    def recording(rows, header, baseline, samples=None, mixed=None):
        captured.update(rows=rows, header=dict(header), baseline=baseline, samples=samples,
                        mixed=mixed)
        return inner(rows, header, baseline, samples, mixed)

    monkeypatch.setattr(bench, "summary_text", recording)
    out_dir, _ = run_benchmark(tmp_path, monkeypatch)

    # Nothing moved: the lines that were there before are in their old order, the two new ones sit
    # behind them, and `main` asserts that pairing against RENDERER_FIELDS itself.
    assert list(captured["header"]) == [
        "checkpoint", "config", "data", "camera_model", "camera_set", "samples", "seed", "mask",
        "image_size", "source", "renderer", "beyond_90_deg", "view_split",
    ]

    text = open(os.path.join(str(out_dir), "summary.txt"), encoding="utf-8").read()
    lines = text.splitlines(True)
    gained = bench.RENDERER_FIELDS + bench.SPLIT_FIELDS
    added = [f"  {key} {captured['header'][key]}\n" for key in gained]
    assert len(added) == 3
    first = lines.index(added[0])
    assert lines[first + 1] == added[1] and lines[first + 2] == added[2], "the lines are adjacent"
    assert lines[first + 3] == "\n", "and they close the header block"

    for line in added:
        assert lines.count(line) == 1, f"added once, not scattered through the file: {line!r}"
        lines.remove(line)
    old_header = {
        key: value for key, value in captured["header"].items() if key not in gained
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


def test_the_per_view_columns_are_appended_and_nothing_in_front_of_them_moves(tmp_path, monkeypatch):
    """The hard condition, measured through the whole harness: the old file is the new file's prefix.

    The file this script wrote before the per view columns existed is reconstructed from the run
    that really happened, by writing the very same row objects with the old schema, and it has to
    come out of `write_csv` byte for byte identical to the new file with its last four fields cut
    off. That pins the whole of the claim: no column moved, none changed format, none changed value,
    and the four new ones sit behind all of them.

    It is the in repository half of the proof. The other half was run once by hand against the
    revision before this change, on this stub, and gave the identical twenty one column file; the
    commit records it. A test cannot hold the old revision, but it can hold this.
    """
    captured = {}
    inner = bench.write_csv

    def recording(path, rows, fields=None):
        captured.update(rows=[dict(row) for row in rows], fields=fields)
        return inner(path, rows, fields)

    monkeypatch.setattr(bench, "write_csv", recording)
    out_dir, _ = run_benchmark(tmp_path, monkeypatch)

    assert captured["fields"] == bench.CSV_FIELDS
    new_text = open(os.path.join(str(out_dir), "cameras.csv"), encoding="utf-8", newline="").read()
    old_path = str(tmp_path / "as_it_was.csv")
    inner(old_path, captured["rows"], OLD_CSV_FIELDS)
    old_text = open(old_path, encoding="utf-8", newline="").read()

    trimmed = "".join(
        line.rsplit(",", len(PER_VIEW_FIELDS))[0] + "\r\n"
        for line in new_text.split("\r\n")
        if line
    )
    assert trimmed == old_text, "a column in front of the new ones moved, changed or was reformatted"
    # The negative control: the file really did grow, so the comparison above is not vacuous.
    assert new_text != old_text and len(new_text) > len(old_text)


def test_a_one_camera_per_scene_run_reports_the_two_readings_as_one_number(tmp_path, monkeypatch):
    """With every view on one camera the pair of columns is one measurement, written twice.

    This is what makes the new columns safe to compare against the old numbers in the log: on every
    checkpoint trained with `model.camera_per_view` off, and on every per view checkpoint whose
    views happen to agree, the two error columns are the same string.
    """
    out_dir, _ = run_benchmark(tmp_path, monkeypatch)
    for row in read_rows(out_dir):
        assert row["fov_pred_mean_per_view"] == row["fov_pred_mean"], row["camera"]
        assert row["fov_err_per_view"] == row["fov_err"], row["camera"]
        assert float(row["fov_view_spread"]) == pytest.approx(0.0, abs=1e-6)
        assert float(row["alpha_view_spread"]) == pytest.approx(0.0, abs=1e-6)


def test_a_camera_per_view_parts_the_two_readings_in_the_table(tmp_path, monkeypatch):
    """The negative control of the test above, and the question the columns were added for.

    The stub predicts the same alpha on average and a different one per view. Everything the old
    schema reports is therefore unchanged to the last digit, including `alpha_pred_mean`, while the
    per view reading moves by degrees. A table with only the old columns could not tell this
    checkpoint from the one above, which is exactly the ambiguity in the sieve table.
    """
    shared_dir, _ = run_benchmark(tmp_path, monkeypatch)
    spread_dir, _ = run_benchmark(tmp_path, monkeypatch, alpha_spread=0.10)
    shared = {row["camera"]: row for row in read_rows(shared_dir)}
    spread = {row["camera"]: row for row in read_rows(spread_dir)}

    for name, before in shared.items():
        after = spread[name]
        for field in OLD_CSV_FIELDS:
            assert after[field] == before[field], f"{name} {field} moved although the mean did not"
        assert float(after["fov_view_spread"]) > 1.0, name
        assert float(after["alpha_view_spread"]) > 0.05, name
        assert float(after["fov_err_per_view"]) != float(after["fov_err"]), name
        # And the one that is the point: the per view reading sees a camera the old column cannot.
        assert abs(float(after["fov_pred_mean_per_view"]) - float(after["fov_pred_mean"])) > 1.0, name

    summary = open(os.path.join(str(spread_dir), "summary.txt"), encoding="utf-8").read()
    assert "the two readings of the predicted field of view" in summary
    assert "mean field of view error per view over 15 cameras" in summary


# --- one test camera per view -------------------------------------------------------------------

DEFAULT_SEED = 20261128
"""The seed `--seed` defaults to, which is what `run_benchmark` runs at and what the mixture pins to."""


def exact_cameras():
    """The test cameras a UCM checkpoint can describe EXACTLY, which is what a floor test needs.

    An equidistant fisheye is not one of them and that is a property of the camera models and not
    of this benchmark: `true_alpha` of a fisheye camera is a least squares UCM fit, so even a model
    that predicts that fit perfectly reads a field of view a little away from the true one. A test
    that demanded zero there would be demanding that one camera model equal another. The pinhole
    and UCM cameras have an exact UCM description (alpha 0 and alpha itself), so on those a perfect
    estimator must read zero, and anything above zero is the measurement and not the estimator.
    """
    return [camera for camera in bench.test_cameras() if camera.model in ("pinhole", "ucm")]


class PerfectModel(FakeModel):
    """An oracle: it predicts exactly the camera every view was really resampled into.

    This is the stub the metric floor is measured with. The benchmark does not hand the model its
    intrinsics, so the oracle reads them off the remap itself, through a recorder wrapped around
    `bench.remap_sample` (`perfect_truth`): whatever cameras the run chose, for whichever views, the
    prediction IS the truth. The error the table then prints can only come from the measurement.

    `target_views` makes the rendered views a subset of the views in a chosen order, which is what
    `ERayZer._split_indices` really does. It matters here more than anywhere else: the camera of the
    j-th RENDERED view sits at row `target_idx[j]` of the intrinsics, so a scoring that took j for
    both numberings would compare one view's prediction against another view's camera and read a
    large error off a perfect estimator.
    """

    def __init__(self, camera_model, views, truth, target_views=None):
        super().__init__(camera_model, views)
        self.truth = truth
        self.target_views = target_views

    def __call__(self, batch, fxfycxcy_override=None):
        result = super().__call__(batch, fxfycxcy_override)
        size = int(batch["image"].shape[-1])
        cameras = self.truth["cameras"]
        intr_px = self.truth["intr_px"]
        width = {"ucm": 5, "eucm": 6}.get(self.camera_model, 4)
        rows = []
        for view, camera in enumerate(cameras):
            row = [float(value) / size for value in intr_px[view].tolist()]
            row += [float(true_alpha(camera)), 1.0][: max(0, width - 4)]
            rows.append(row[:width])
        result.fxfycxcy = torch.tensor(rows, dtype=torch.float32, device=result.render.device)
        if self.target_views is not None:
            idx = torch.tensor(list(self.target_views), device=result.render.device)
            result.target_idx = idx[None]
            result.target_image = result.target_image[:, idx]
            result.render = result.render[:, idx]
            result.c2w_target = result.c2w_target[:, idx]
        chosen = result.target_idx[0].tolist()
        result.fxfycxcy_target = torch.tensor(
            [[[value * size for value in rows[view][:4]] + rows[view][4:] for view in chosen]],
            dtype=torch.float32, device=result.render.device,
        )
        return result


def perfect_truth(monkeypatch):
    """Record what every pass was really drawn with, so the oracle above can predict it."""
    truth = {}
    inner = bench.remap_sample

    def recording(frames, cameras, size, supersample):
        images, valid, intr_px = inner(frames, cameras, size, supersample)
        truth["cameras"] = list(cameras)
        truth["intr_px"] = intr_px.detach().clone()
        return images, valid, intr_px

    monkeypatch.setattr(bench, "remap_sample", recording)
    return truth


def run_perfect(tmp_path, monkeypatch, extra=(), target_views=None):
    truth = perfect_truth(monkeypatch)
    names = ",".join(bench.camera_name(camera) for camera in exact_cameras())
    return run_benchmark(
        tmp_path, monkeypatch, camera_model="ucm",
        extra=("--cameras", names, "--samples", "6", *extra),
        model_factory=lambda camera_model, views: PerfectModel(
            camera_model, views, truth, target_views
        ),
    )


def test_a_perfect_estimator_measures_zero_error_on_mixed_cameras(tmp_path, monkeypatch):
    """The promise of the mixed mode, and the one test this work is worth having for.

    A model that predicts exactly the camera every view was drawn with has to read as exactly that
    in the table. This project has already found a metric floor of 3.8 to 5.0 degrees once, on a
    criterion whose limit is 5.0, and it was found this way: a perfect estimator read as several
    degrees off because the metric averaged PARAMETERS over views whose cameras differed and
    compared the result against a mean of the true fields of view. Neither mean belongs to a
    camera, and the gap between them is a property of the curve (`predicted_camera_per_view`), not
    of the model.

    So the error here is zero to the digits the file is written with, on every row of a run whose
    views really were drawn with different cameras. The sibling test
    `test_averaging_the_parameters_over_mixed_views_is_the_floor_this_pins` shows what the number
    would be under the reduction this one forbids.
    """
    out_dir, _ = run_perfect(tmp_path, monkeypatch, extra=("--mixed-cameras",))
    rows = read_rows(out_dir)
    assert rows, "the oracle has to be scored on something"
    for row in rows:
        assert float(row["fov_err"]) == pytest.approx(0.0, abs=1e-3), row["camera"]
        assert float(row["fov_err_per_view"]) == pytest.approx(0.0, abs=1e-3), row["camera"]
        assert float(row["alpha_err"]) == pytest.approx(0.0, abs=1e-6), row["camera"]
        assert float(row["fov_pred_mean"]) == pytest.approx(float(row["fov_true"]), abs=1e-3)
        assert int(row["fov_pass"]) == 1, row["camera"]
        # The printed digits, not only the parsed float: a floor of a few thousandths would still
        # be a floor, and the file is what a reader of the sieve table sees.
        assert row["fov_err"] == "0.0000", row["camera"]
        assert row["fov_err_per_view"] == "0.0000", row["camera"]

    summary = open(os.path.join(str(out_dir), "summary.txt"), encoding="utf-8").read()
    assert "mean field of view error over" in summary and "0.00 deg" in summary
    assert "FAIL" not in summary


def test_a_perfect_estimator_measures_zero_error_with_one_camera_per_sample(tmp_path, monkeypatch):
    """The same oracle through the plain path, so the floor is pinned on both modes.

    Without this the test above could pass on a mixed run and leave a floor sitting in the scoring
    every other run of this benchmark goes through.
    """
    out_dir, _ = run_perfect(tmp_path, monkeypatch)
    rows = read_rows(out_dir)
    assert len(rows) == len(exact_cameras())
    for row in rows:
        assert row["fov_err"] == "0.0000", row["camera"]
        assert row["fov_err_per_view"] == "0.0000", row["camera"]
        assert float(row["alpha_err"]) == pytest.approx(0.0, abs=1e-6), row["camera"]


def test_a_perfect_estimator_reads_zero_through_a_non_contiguous_view_split(tmp_path, monkeypatch):
    """And with the rendered views a reordered subset, which is what the real model hands back.

    The camera of the j-th rendered view is row `target_idx[j]` of the intrinsics, not row j. Taking
    j for both numberings is the one mistake in this mode that a stub with every view as a target
    view cannot catch, and it would show up as a large error on a perfect estimator, which is the
    worst possible way to find it.
    """
    out_dir, _ = run_perfect(
        tmp_path, monkeypatch, extra=("--mixed-cameras",), target_views=(3, 1)
    )
    rows = read_rows(out_dir)
    assert rows
    for row in rows:
        assert row["fov_err"] == "0.0000", row["camera"]
        assert row["alpha_err"][:8] == "0.000000", row["camera"]
    # Two rendered views out of four, so half the estimates of the run above and no more.
    assert sum(int(row["n_samples"]) for row in rows) == 2 * 6

    # And the estimates landed in the rows of the cameras of views 3 and 1, which is the half a
    # zero error cannot pin on its own: reading the camera of the rendered view j out of row j of
    # the intrinsics is SELF CONSISTENT, it files view 0's prediction under view 0's camera and
    # reads zero, while scoring it against view 3's image and counting it for the wrong camera.
    names = [bench.camera_name(camera) for camera in exact_cameras()]
    expected = {}
    for chosen in bench.mixed_assignment(len(names), 6, 4, DEFAULT_SEED):
        for view in (3, 1):
            name = names[chosen[view]]
            expected[name] = expected.get(name, 0) + 1
    assert {str(row["camera"]): int(row["n_samples"]) for row in rows} == expected


def test_a_deliberately_wrong_estimator_does_not_read_zero(tmp_path, monkeypatch):
    """The negative control: the zero above is a measurement and not a constant.

    `FakeModel` predicts one fixed camera whatever it is shown, which on a mixed run is wrong for
    almost every view, and the table has to say so.
    """
    out_dir, _ = run_benchmark(
        tmp_path, monkeypatch,
        extra=("--cameras", ",".join(bench.camera_name(c) for c in exact_cameras()),
               "--samples", "6", "--mixed-cameras"),
    )
    rows = read_rows(out_dir)
    assert rows
    assert max(float(row["fov_err"]) for row in rows) > 5.0


def test_averaging_the_parameters_over_mixed_views_is_the_floor_this_pins():
    """What the forbidden reduction would report for the oracle, in degrees, on one mixed sample.

    The views are four different cameras and the prediction is each view's own camera, exactly.
    Reading it per view gives the truth back. Averaging the PARAMETERS over the views first and
    converting once gives a field of view that belongs to no view, and comparing it against the
    mean of the true fields of view is the shape of the measurement that produced a floor of
    several degrees in this project. The gap is asserted to be large, because a test that only
    demanded "zero per view" would pass just as happily on a benchmark that never mixed anything.
    """
    size = 256
    cameras = [
        AugCamera("pinhole", 60.0), AugCamera("ucm", 130.0, 0.4),
        AugCamera("ucm", 190.0, 0.62), AugCamera("ucm", 160.0, 0.8),
    ]
    rows = torch.tensor(
        [
            [focal_for_fov(c.model, c.fov_deg, size, c.alpha) / size] * 2
            + [0.5, 0.5, float(bench.true_alpha(c))]
            for c in cameras
        ],
        dtype=torch.float32,
    )
    true_mean = float(np.mean([c.fov_deg for c in cameras]))

    per_view = bench.predicted_camera_per_view(rows, "ucm")["fov_pred_per_view"]
    assert per_view == pytest.approx(true_mean, abs=1e-3), "every view read on its own is exact"

    averaged, _ = bench.predicted_camera(rows, "ucm")
    assert abs(averaged - true_mean) > 3.0, (
        "the reduction this mode must not use reads a perfect estimator as degrees off"
    )


def test_the_mixed_assignment_is_drawn_from_the_seed_and_nothing_else():
    """Reproducible, balanced, and the same run only longer when more samples are asked for."""
    first = bench.mixed_assignment(12, 5, 4, 7)
    assert first == bench.mixed_assignment(12, 5, 4, 7), "two runs of one seed are one assignment"
    assert first != bench.mixed_assignment(12, 5, 4, 8), "and the seed really decides it"
    assert bench.mixed_assignment(12, 9, 4, 7)[:5] == first, "a longer run contains the shorter one"
    assert all(len(chosen) == 4 for chosen in first)

    counts = {index: 0 for index in range(12)}
    for chosen in bench.mixed_assignment(12, 10, 4, 7):
        for index in chosen:
            counts[index] += 1
    assert max(counts.values()) - min(counts.values()) <= 1, (
        "every camera is drawn equally often, so no row rests on one estimate while another rests "
        "on ten"
    )
    assert all(len(set(chosen)) == len(chosen) for chosen in bench.mixed_assignment(12, 3, 4, 7)), (
        "the views inside a sample are different cameras, which is what the mode exists for"
    )


def test_the_mixture_is_a_stream_of_its_own_and_does_not_move_the_frames(tmp_path, monkeypatch):
    """Switching the option on must not change which frames are scored, or nothing is comparable."""
    plain_dir, _ = run_benchmark(tmp_path, monkeypatch, extra=("--samples", "3"))
    mixed_dir, _ = run_benchmark(
        tmp_path, monkeypatch, extra=("--samples", "3", "--mixed-cameras")
    )

    def frame_lines(out_dir):
        text = open(os.path.join(str(out_dir), "summary.txt"), encoding="utf-8").read()
        return [line.split(" cameras ")[0] for line in text.splitlines() if " frames [" in line]

    assert frame_lines(plain_dir) == frame_lines(mixed_dir)
    assert len(frame_lines(plain_dir)) == 3


def test_the_assignment_that_ran_is_written_into_the_report(tmp_path, monkeypatch):
    """A row of a mixed table cannot be read later without knowing which views went into it."""
    out_dir, _ = run_benchmark(
        tmp_path, monkeypatch, extra=("--samples", "6", "--mixed-cameras")
    )
    summary = open(os.path.join(str(out_dir), "summary.txt"), encoding="utf-8").read()
    names = [bench.camera_name(camera) for camera in bench.test_cameras()]
    expected = bench.mixed_assignment(len(names), 6, 4, DEFAULT_SEED)

    assert "frames and the test camera of every view" in summary
    for chosen in expected:
        assert f"cameras {[names[index] for index in chosen]}" in summary
    assert f"salt {bench.MIXED_SEED_SALT}" in summary
    assert "mixed cameras." in summary
    assert "n counts SINGLE VIEW estimates" in summary
    assert "views drawn" in summary
    assert "spread of the TRUE field of view" in summary
    # The two error columns agree there because a record is one view, and the file has to say so:
    # the sentence above them says they agree when the views share a camera, which is not the case.
    assert "a record is ONE view" in summary


def test_a_mixed_run_scores_one_record_per_rendered_view(tmp_path, monkeypatch):
    """n_samples counts estimates there, and they add up to every rendered view of every sample."""
    out_dir, model = run_benchmark(
        tmp_path, monkeypatch, extra=("--samples", "6", "--mixed-cameras")
    )
    rows = read_rows(out_dir)
    assert len(model.seen) == 6, "one forward pass per sample, not one per test camera"
    assert sum(int(row["n_samples"]) for row in rows) == 6 * 4
    names = [bench.camera_name(camera) for camera in bench.test_cameras()]
    expected = {name: 0 for name in names}
    for chosen in bench.mixed_assignment(len(names), 6, 4, DEFAULT_SEED):
        for index in chosen:
            expected[names[index]] += 1
    for row in rows:
        assert int(row["n_samples"]) == expected[str(row["camera"])], row["camera"]


def test_a_camera_no_view_was_drawn_with_is_left_out_and_named(tmp_path, monkeypatch):
    """A row of NaN reading FAIL would blame the checkpoint for a camera it was never shown."""
    out_dir, _ = run_benchmark(tmp_path, monkeypatch, extra=("--mixed-cameras",))
    rows = read_rows(out_dir)
    assert len(rows) == 4, "one sample of four views covers four of the fifteen cameras"
    assert all(int(row["n_samples"]) == 1 for row in rows)
    summary = open(os.path.join(str(out_dir), "summary.txt"), encoding="utf-8").read()
    assert "cameras no rendered view was drawn with" in summary
    assert "11 of 15" in summary
    assert "nan" not in summary.lower().split("cameras no rendered view")[0].replace("\n", " ")


def test_remapping_view_by_view_is_the_remap_of_the_whole_sample():
    """The plain path through the new code is the old call, down to the tensors it returns."""
    frames = [
        np.full((FISH_SIZE, FISH_SIZE, 3), value, dtype=np.uint8) for value in (10, 120, 250)
    ]
    camera = AugCamera("ucm", 160.0, 0.62)
    images, valid, intr, _ = remap_views(frames, camera, 64, supersample=1)
    got_images, got_valid, got_intr = bench.remap_sample(frames, [camera] * 3, 64, 1)
    assert torch.equal(got_images, images)
    assert torch.equal(got_valid, valid)
    assert torch.equal(got_intr, intr[None].expand(3, -1))


def test_the_mask_follows_the_camera_of_each_view_once_they_differ():
    """The scored pixel set is a property of the view as soon as the views differ.

    Measured on the "valid" mask, where the difference is visible: the circle of "circle" is the
    disc spanning the image width about the principal point, which every test camera shares by
    construction (cx and cy are half the width for all of them), so the mode where a per view mask
    could silently collapse into one is this one.
    """
    frame = np.full((FISH_SIZE, FISH_SIZE, 3), 128, dtype=np.uint8)
    narrow, wide = AugCamera("pinhole", 60.0), AugCamera("ucm", 190.0, 0.8)
    _, valid, intr = bench.remap_sample([frame, frame], [narrow, wide], 64, 1)
    assert not torch.equal(valid[0], valid[1]), "a 60 degree pinhole and a 190 degree UCM differ"
    mask = bench.scoring_mask(valid, intr, 64, 64, "valid")
    assert mask.shape[0] == 2 and not torch.equal(mask[0], mask[1])
    assert bench.scoring_mask(valid, intr, 64, 64, "circle").shape[0] == 2

    # And with one camera for both views every row is the same mask, which is the reason the gather
    # onto the rendered views changes no number in a plain run.
    _, same_valid, same_intr = bench.remap_sample([frame, frame], [narrow, narrow], 64, 1)
    same = bench.scoring_mask(same_valid, same_intr, 64, 64, "valid")
    assert torch.equal(same[0], same[1])


def test_the_mask_is_gathered_onto_the_rendered_views_and_not_sliced():
    """The rendered views are a subset in their own order, so a prefix slice is the wrong mask."""
    mask = torch.arange(4, dtype=torch.float32).reshape(4, 1, 1, 1)
    got = bench.target_views_mask(mask, torch.tensor([[3, 1]]))
    assert got.flatten().tolist() == [3.0, 1.0]
    # One row for the whole sample is left alone, which is what a front set run hands in.
    assert bench.target_views_mask(mask[:1], torch.tensor([[3, 1]])).shape[0] == 1
    assert bench.target_views_mask(None, torch.tensor([[0]])) is None


def test_the_mixed_mode_refuses_what_it_cannot_mean(tmp_path):
    with pytest.raises(ValueError, match="needs --camera-set remap"):
        bench.main(["--config", CONFIG, "--checkpoint", CONFIG, "--data", str(tmp_path),
                    "--out-dir", str(tmp_path), "--camera-set", "front", "--mixed-cameras"])
    with pytest.raises(ValueError, match="moves ONE focal length"):
        bench.main(["--config", CONFIG, "--checkpoint", CONFIG, "--data", str(tmp_path),
                    "--out-dir", str(tmp_path), "--mixed-cameras", "--refine"])
    with pytest.raises(ValueError, match="every view would get the same one"):
        bench.main(["--config", CONFIG, "--checkpoint", CONFIG, "--data", str(tmp_path),
                    "--out-dir", str(tmp_path), "--mixed-cameras", "--cameras", "pinhole_090"])


class SplitModel(FakeModel):
    """A stub that draws its target views at random out of the global torch generator.

    That is what `ERayZer._split_indices` does whenever `training.random_split` is on, which the
    shipped config has, and nothing in this benchmark seeded it. The stub reproduces exactly that
    one property so the seeding can be measured through the whole harness rather than asserted of
    a function in isolation.
    """

    def __call__(self, batch, fxfycxcy_override=None):
        result = super().__call__(batch, fxfycxcy_override)
        views = int(result.target_idx.shape[1])
        chosen, _ = torch.randperm(views)[: max(2, views // 2)].sort()
        result.target_idx = chosen[None].to(result.render.device)
        result.target_image = result.target_image[:, chosen]
        result.render = result.render[:, chosen]
        result.c2w_target = result.c2w_target[:, chosen]
        result.fxfycxcy_target = result.fxfycxcy_target[:, chosen]
        return result


def test_two_mixed_runs_of_one_checkpoint_write_the_identical_table(tmp_path, monkeypatch):
    """The target view split decides WHICH CAMERA an estimate belongs to, so it has to be pinned.

    `_split_indices` draws the input views with `torch.randperm` from the global generator, and
    the benchmark seeded nothing, so two runs of one checkpoint scored different views. In a plain
    run that moved psnr and ssim; in a mixed run it moves the rows themselves, their counts and
    their field of view numbers, which is the table a feature decision is read off.

    Run twice with a stub that really draws its split, and the file has to come back character for
    character. The control is the same pair of runs with the seeding taken out, which must NOT
    agree, or this test would pass on a stub that never randomised anything.
    """
    def run():
        out_dir, _ = run_benchmark(
            tmp_path, monkeypatch, extra=("--samples", "6", "--mixed-cameras"),
            model_factory=lambda camera_model, views: SplitModel(camera_model, views),
        )
        return open(os.path.join(str(out_dir), "cameras.csv"), encoding="utf-8",
                    newline="").read()

    torch.manual_seed(1)
    first = run()
    torch.manual_seed(2)
    assert run() == first, "two runs of one checkpoint have to produce one table"

    # The negative control: without the seeding the two runs part, so the equality above is the
    # seeding and not a stub that happens to be deterministic.
    monkeypatch.setattr(bench, "view_split_seed", lambda seed, sample_number: None)
    torch.manual_seed(3)
    loose_first = run()
    torch.manual_seed(4)
    assert run() != loose_first, "the stub really does draw its split at random"


def test_the_seeded_view_split_is_named_in_the_header(tmp_path, monkeypatch):
    """A reader has to be able to tell a run with a drawn split from one with a pinned split."""
    out_dir, _ = run_benchmark(tmp_path, monkeypatch)
    summary = open(os.path.join(str(out_dir), "summary.txt"), encoding="utf-8").read()
    assert f"  view_split target views drawn per sample from torch seeded with {DEFAULT_SEED}" in summary
    assert bench.view_split_seed(7, 0) != bench.view_split_seed(7, 1), "per sample, not per run"
    assert bench.view_split_seed(7, 0) != bench.view_split_seed(8, 0), "and out of --seed"
    assert bench.view_split_seed(7, 3) == bench.view_split_seed(7, 3)


def test_the_head_numbers_are_weighted_by_the_estimates_behind_each_row():
    """An unweighted mean over rows that rest on different counts is not the error per estimate.

    Two cameras, one with nine estimates at one degree and one with a single estimate at a hundred.
    The mean over the rows is 50.5 degrees and the mean over the estimates is 10.9, and the
    criterion is about an estimate. A plain run has one weight for every row, so the same code
    path has to give the old number back there, which the byte identity of a plain run pins.
    """
    rows = [
        {"camera": "a", "camera_model": "ucm", "fov_true": 160.0, "fov_pred_mean": 161.0,
         "fov_err": 1.0, "fov_pass": 1, "alpha_true": 0.6, "alpha_pred_mean": 0.6,
         "alpha_err": 0.01, "psnr": 30.0, "ssim": 0.9, "RPA@5": 1.0, "RPA@15": 1.0, "RPA@30": 1.0,
         "n_samples": 9, "n_finite_fov": 9, "n_finite_psnr": 9},
        {"camera": "b", "camera_model": "ucm", "fov_true": 190.0, "fov_pred_mean": 90.0,
         "fov_err": 100.0, "fov_pass": 0, "alpha_true": 0.6, "alpha_pred_mean": 0.3,
         "alpha_err": 0.30, "psnr": 10.0, "ssim": 0.1, "RPA@5": 0.0, "RPA@15": 0.0, "RPA@30": 0.0,
         "n_samples": 1, "n_finite_fov": 1, "n_finite_psnr": 1},
    ]
    plain = bench.summary_text(rows, {}, None)
    assert "mean field of view error over 2 cameras 50.50 deg" in plain
    assert "mean psnr 20.000" in plain

    weighted = bench.summary_text(rows, {}, None, None, {"counts": {}, "uncovered": []})
    assert "mean field of view error over 2 cameras 10.90 deg" in weighted
    assert "mean psnr 28.000" in weighted
    assert "mean ssim 0.8200" in weighted
    assert "mean alpha error above 120 deg 0.0390 over 2 cameras" in weighted
    assert "mean alpha error above 120 deg 0.1550 over 2 cameras" in plain
    assert "weighted by n" in weighted


def test_a_mixed_run_that_missed_cameras_warns_where_the_head_numbers_are():
    """A head number over an incomplete camera set is not the head number of a full run."""
    rows = [
        {"camera": "a", "camera_model": "ucm", "fov_true": 160.0, "fov_pred_mean": 161.0,
         "fov_err": 1.0, "fov_pass": 1, "alpha_true": 0.6, "alpha_pred_mean": 0.6,
         "alpha_err": 0.01, "psnr": 30.0, "ssim": 0.9, "RPA@5": 1.0, "RPA@15": 1.0, "RPA@30": 1.0,
         "n_samples": 3, "n_finite_fov": 3, "n_finite_psnr": 3},
    ]
    text = bench.summary_text(
        rows, {}, None, None, {"counts": {"a": 3}, "uncovered": ["b", "c"]}
    )
    head = text.split("the two readings")[0]
    assert "WARNING: 2 of 3 test cameras got no estimate at all (b, c)" in head
    assert "NOT comparable against a run that covered the whole set" in head


def test_a_baseline_from_the_other_camera_mode_is_refused(tmp_path):
    """The obvious workflow, a mixed run against the plain baseline already in the log."""
    plain = str(tmp_path / "plain.csv")
    with open(plain, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=bench.CSV_FIELDS)
        writer.writeheader()
    mixed = str(tmp_path / "mixed.csv")
    with open(mixed, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=bench.CSV_FIELDS + bench.MIXED_FIELDS)
        writer.writeheader()

    with pytest.raises(ValueError, match="one camera per sample run and this is a one camera per view"):
        bench.summary_text([], {}, plain, None, {"counts": {}, "uncovered": []})
    with pytest.raises(ValueError, match="one camera per view run and this is a one camera per sample"):
        bench.summary_text([], {}, mixed)
    # And the two matching pairs go through, or the refusal would have shut the option off.
    assert bench.summary_text([], {}, plain) is not None
    assert bench.summary_text([], {}, mixed, None, {"counts": {}, "uncovered": []}) is not None


def test_a_mixed_table_says_so_and_a_plain_one_carries_no_such_column(tmp_path, monkeypatch):
    """The mode has to be recoverable from the data file, not only from the report next to it."""
    mixed_dir, _ = run_benchmark(
        tmp_path, monkeypatch, extra=("--samples", "6", "--mixed-cameras")
    )
    with open(os.path.join(str(mixed_dir), "cameras.csv"), encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        assert reader.fieldnames == bench.CSV_FIELDS + bench.MIXED_FIELDS
        assert all(row["camera_mix"] == "per_view" for row in reader)

    plain_dir, _ = run_benchmark(tmp_path, monkeypatch)
    with open(os.path.join(str(plain_dir), "cameras.csv"), encoding="utf-8", newline="") as handle:
        assert csv.DictReader(handle).fieldnames == bench.CSV_FIELDS


def test_every_estimate_is_scored_on_its_own_view_and_not_on_the_mean_of_them(tmp_path, monkeypatch):
    """The image scores of a mixed row are THAT view, which no other test could tell apart.

    Averaging the image metrics over all rendered views and writing the same number into every
    estimate of the sample passes every other test in this file: the field of view columns do not
    move, the row assignment does not move, the counts do not move, and `cameras.csv` quietly
    carries a psnr that belongs to the sample instead of to the camera of the row. So the per view
    mse that `evaluate.image_metrics` really produced is captured and every row is checked against
    the one view it is about, plus the control that those views do not all score the same.
    """
    seen = []
    inner = evaluate.image_metrics

    def recording(pred, target, mask):
        metrics = inner(pred, target, mask)
        seen.append(metrics["mse"].detach().clone())
        return metrics

    monkeypatch.setattr(evaluate, "image_metrics", recording)
    out_dir, _ = run_benchmark(tmp_path, monkeypatch, extra=("--mixed-cameras",))

    # One scoring per estimate, all of them the same call on the same render: the records
    # differ in which view they reduce over and in nothing else, see `image_scores`.
    assert len(seen) == 4 and all(torch.equal(seen[0], other) for other in seen[1:])
    per_view = seen[0][0].tolist()
    assert len(set(f"{value:.8f}" for value in per_view)) == len(per_view), (
        "the views of a mixed sample have to score differently, or the check below is vacuous"
    )

    names = [bench.camera_name(camera) for camera in bench.test_cameras()]
    chosen = bench.mixed_assignment(len(names), 1, 4, DEFAULT_SEED)[0]
    rows = {row["camera"]: row for row in read_rows(out_dir)}
    assert len(rows) == 4
    for view, index in enumerate(chosen):
        row = rows[names[index]]
        # The file carries eight decimals, so the comparison is to the digits it holds.
        assert float(row["mse"]) == pytest.approx(per_view[view], abs=1e-8), names[index]
        assert float(row["psnr"]) == pytest.approx(
            -10.0 * math.log10(max(per_view[view], 1e-8)), abs=1e-3
        )


def test_the_mixed_option_is_passed_on_by_the_slurm_script():
    """The option is only usable on the cluster if the job script forwards it."""
    script = open(os.path.join(REPO_ROOT, "slurm", "camera_benchmark.sh"), encoding="utf-8").read()
    assert 'MIXED_CAMERAS:-' in script and "--mixed-cameras" in script
    assert "MIXED_CAMERAS=1" in script, "and it has to be named in the header so it can be found"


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
    # One camera per view, repeated here because this fixture draws every view with one camera;
    # the signature takes a list because the mixed camera mode really does hand it several.
    got = bench.source_lines(
        dataset, sample, frames, [camera] * len(frames), images, valid, torch.tensor([0, 1])
    )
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
    straight = bench.source_lines(
        dataset, sample, frames, [camera] * len(frames), images, valid, torch.tensor([0, 1])
    )
    reversed_order = bench.source_lines(
        dataset, sample, frames, [camera] * len(frames), images, valid, torch.tensor([1, 0])
    )
    assert not torch.allclose(straight[0, 0], straight[1, 0]), "the two frames must differ at all"
    assert torch.equal(reversed_order[0], straight[1])
    assert torch.equal(reversed_order[1], straight[0])

    # And against the map itself, so that the order is right and not merely self consistent.
    expected, _ = map_fisheye_pixels(chains[sample.frames[1]], camera, size)
    assert torch.allclose(reversed_order[0, 0], torch.from_numpy(expected[0]), atol=1e-5)

    # A single input view, which is the shape a prefix slice reproduces and the content it does not.
    only_second = bench.source_lines(
        dataset, sample, frames, [camera] * len(frames), images, valid, torch.tensor([1])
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
        bench.source_lines(
            dataset, sample, frames, [camera] * len(frames), images, valid, torch.tensor([0, 1])
        )

    dataset.line_native_size = 0
    dataset.line_cache_dir = "/some/cache"
    with pytest.raises(RuntimeError, match="line cache is configured"):
        bench.source_lines(
            dataset, sample, frames, [camera] * len(frames), images, valid, torch.tensor([0, 1])
        )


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


def test_the_benchmark_refuses_a_checkpoint_built_with_the_wrong_camera_per_view(tmp_path):
    """`load_model` inherits the guard, which is the path this table is actually produced through.

    The benchmark is where the damage would be done: the weights of the two arms are the same set,
    so a mismatch produces fifteen rows of plausible numbers for a model that was never trained,
    and nothing in `cameras.csv` or `summary.txt` would say so. The check lives in
    `evaluate.check_checkpoint_config` and its own behaviour is pinned in
    `tests/test_camera_per_view.py`; what this pins is that the benchmark goes through it.
    """
    path = str(tmp_path / "per_view.pt")
    torch.save({"model": {}, "config": {"model": {"camera_per_view": True}}}, path)
    config = edict({
        "model": {"class_name": "torch.nn.Identity", "camera_per_view": False},
        "inference": False,
    })
    with pytest.raises(ValueError, match="trained with model.camera_per_view true"):
        bench.load_model(config, path, torch.device("cpu"))
