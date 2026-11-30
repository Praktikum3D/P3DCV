#!/usr/bin/env python
"""Score one checkpoint on cameras whose true focal length and alpha we know.

The question this answers is the one the weekend goal is measured by: given images of a camera the
model has never seen and is not told about, how close does it get to that camera, and does it still
reconstruct well. The test cameras are made by resampling the 195 degree `lcam_fish` ground truth
frames of an environment into a camera of our choosing (`training/camera_augmentation.py`), so the
true field of view is exact by construction and the true alpha is either exact (pinhole, UCM) or the
UCM fit of the true mapping (equidistant fisheye). `--camera-set front` instead evaluates the real
`lcam_front` pinhole frames as they are.

Three properties make the numbers comparable across checkpoints, and all three are deliberate:

* the test camera list is fixed in code, with no randomness in it at all,
* the frames are selected from a seed that does not depend on the checkpoint or on the camera, so
  every model sees the same pixels,
* the scoring mask is a function of the TEST camera alone, never of the predicted one, so two models
  with different predicted cameras are scored on the very same pixel set (`--mask`).

Output in `--out-dir`:

* `cameras.csv`, one row per test camera, schema `CSV_FIELDS` below. The predicted field of view is
  reported under two reductions, `fov_err` with the parameters averaged over the views first and
  `fov_err_per_view` with every view converted first, because the model now predicts alpha per view
  and the two are then different numbers (`predicted_camera_per_view`),
* `summary.txt`, the same numbers as a table plus the pass or fail of the five degree criterion,
  and a header that names what drew the images (`RENDERER_FIELDS`),
* `panel_<family>.png`, ground truth next to the rendering for every camera of one model family.

`--mixed-cameras` changes what a SAMPLE is, and nothing else. Without it, and that is the default,
every view of a sample is resampled into one test camera, which is the only shape this benchmark has
ever had and the reason it cannot see what a per view camera head is for: a model that predicts one
camera per scene and one that predicts a camera per view are asked the same question by a scene
whose views share a lens, so the table can show what the per view head costs there and never what it
buys. With the option, every view of a sample gets its OWN test camera out of the fixed list, pinned
by `--seed` (`mixed_assignment`) and written into `summary.txt` view by view, and every rendered view
is then scored as one estimate against the camera IT was drawn with. A row of `cameras.csv` is still
one test camera; `n_samples` counts single view estimates of it instead of scenes. Nothing is
averaged over views, which is the point: the five degree criterion is a criterion per estimate, and
`fov_err` averaged over views of different cameras would compare one mean against several truths.
The option is off by default and with it off the output is byte for byte what it was.

`--refine` adds an optional stage between the forward pass and the scoring: the camera of every
single sample is handed to the per scene refinement of `training/camera_refine.py` before it is
measured, and the refined field of view is reported next to the predicted one (`REFINE_FIELDS`).
Its plumb lines come from the sharp source frames and are mapped into the test camera analytically
(`source_lines`), because lines read off the 256 pixel views would measure the blur of the
reconstruction rather than the camera. With the option off nothing about this stage runs and
`cameras.csv` is unchanged, byte for byte, which matters because every number in the log of this
project was produced by it and because every evaluation of this project reads that file and only
that file. `summary.txt` is the one artifact that did change for a plain run, by the two lines of
`RENDERER_FIELDS` and by nothing else.

A refined run then renders the target views a SECOND time, with the refined camera and the frozen
scene, and scores them against the very same target images on the very same pixels
(`rescore_refined`). That is the other half of the question the benchmark exists for: the field of
view error says the camera got better, `psnr_refined` and `ssim_refined` say whether the picture
did. Both answers are worth having and they mean different things. The Gaussians are pixel aligned
to the input views under the PREDICTED camera, so a more correct camera may well fit the already
built scene worse; a drop would say the refinement is a camera estimator whose result the
reconstruction would have to be rebuilt with, a rise would say it improves the product itself.
`circle_drawn` and `circle_drawn_refined` go with those two as a diagnostic, never as part of the
metric: how much of the scored image circle each of the two cameras can draw at all.

And then a THIRD pass, which is the rebuild the paragraph above says the answer would need
(`rebuild_with_refined`): the same images through the model once more with the refined camera
substituted for the predicted one, so the rays, the Gaussians and the render all come from it and
the scene is built with it rather than moved onto it. `psnr_rebuilt` and `ssim_rebuilt` are scored
against the same target images on the same pixels as the other two, so the three psnr columns of a
row are one comparison. It costs a second forward pass and roughly doubles the model time of a
sample, which is the price of the only column that can say whether the refined camera is a better
reconstruction rather than a better number.

Example:

    python scripts/camera_benchmark.py \
        --config config/erayzer_train_tartanair.yaml \
        --checkpoint /mnt/projects/p3dcv/anycam/checkpoints/runs/b90-ucm-long/last.pt \
        --data /mnt/projects/p3dcv/anycam/data/tartanair/HongKong/Data_hard/image_lcam_fish.zip \
        --out-dir ~/runs/bench/b90-ucm-long-HongKong
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import sys
import time
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from easydict import EasyDict as edict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import evaluate  # noqa: E402  (the repository root has to be on the path first)
from erayzer_core.model.utils_gaussian import UCM_MODELS, camera_theta, render_mask  # noqa: E402
from erayzer_core.utils.camera_eval import evaluate_camera_pose_metrics  # noqa: E402
from training.camera_augmentation import (  # noqa: E402
    DEFAULT_SUPERSAMPLE,
    FISH_FOV_DEG,
    AugCamera,
    remap_views,
    true_alpha,
    ucm_theta_max,
)
from training.camera_refine import (  # noqa: E402
    DEFAULT_DETECT_SIZE,
    DEFAULT_LOG_F_LIMIT,
    DEFAULT_STEPS,
    RefineResult,
    RefineScene,
    detect_scene_lines,
    refine_camera,
)
from training.datasets import build_dataset as build_config_dataset  # noqa: E402
# The spread over the views of one scene, the very function `train.camera_stats` logs the
# `camera/*_spread` keys with. Imported rather than reimplemented so that a number in this table and
# a number in wandb mean the same thing, down to the unbiased standard deviation and to returning
# nothing when a scene has fewer than two views.
from train import view_spread  # noqa: E402

# --- the test cameras ---------------------------------------------------------------------------

PINHOLE_FOVS: Tuple[float, ...] = (60.0, 90.0, 120.0)
"""Pinhole fields of view across the image width. 120 is as wide as a pinhole stays usable."""

FISHEYE_FOVS: Tuple[float, ...] = (120.0, 150.0, 195.0)
"""Equidistant fisheye fields of view. 195 is the source camera itself, so that row is a resize."""

UCM_FOVS: Tuple[float, ...] = (130.0, 160.0, 190.0)
UCM_ALPHAS: Tuple[float, ...] = (0.4, 0.62, 0.8)
"""UCM cameras, every combination whose alpha can reach its field of view (see `test_cameras`).

0.62 is roughly the alpha an equidistant 195 degree camera fits to, so that column is the shape the
training data has; 0.4 and 0.8 sit on either side of it.
"""

RENDERER_FIELDS = ("renderer", "beyond_90_deg")
"""Header lines of EVERY `summary.txt`, naming what drew the images.

The renderer and its tile mode decide whether anything is drawn more than 90 degrees off axis at
all, and therefore what psnr means on a camera wider than 180 degrees. That is as true of the
ordinary psnr column as of the refined one, so these two lines are not part of the `--refine`
block: a reader of any run of this benchmark needs them, and looking them up in the config of a
checkpoint afterwards is exactly the work the header exists to save.

They are the one deliberate break in the byte identity of a plain run, and it is a break in
`summary.txt` only. `cameras.csv` carries no new column without `--refine` and must not: every
evaluation of this project hangs off that file. `summary.txt` is read by people, two header lines
change no analysis, and their absence made one impossible. `tests` pins the break to exactly these
two lines and the one of `SPLIT_FIELDS`, see
`test_a_plain_summary_differs_from_the_old_one_only_by_the_renderer_lines`.
"""

SPLIT_FIELDS = ("view_split",)
"""Header line of EVERY `summary.txt` naming the seed the target views are drawn from.

It is the second deliberate break in the byte identity of a plain run and, unlike the two lines
above it, it reports a change to a NUMBER. `view_split_seed` has the full account: the target views
used to be drawn from the global torch generator, which nothing seeded, so psnr, ssim and the pose
metrics of a plain run moved between two runs of one checkpoint and two checkpoints were scored on
different views. Seeding them fixes that, and the price is that the psnr of a plain run is no
longer the psnr the same command printed before this change. Nothing REPRODUCIBLE changed: the
frames, the test cameras and every field of view column were deterministic before and are
unchanged, and the numbers that move are exactly the ones that were drawn at random. A reader of
any run needs to know which of the two it is holding, which is what this line is for.
"""

FOV_LIMIT_DEG = 5.0
"""The success criterion: the mean field of view error of a camera may be about five degrees."""

WIDE_LIMIT_DEG = 120.0
"""Above this field of view the alpha of a camera is visible in the image, so its error counts."""

FRONT_FOV_DEG = 90.0
"""Field of view across the width of the real TartanAir `lcam_front` pinhole frames.

Not measured by us. It is the convention `training/tartanair_dataset.py` already builds its
intrinsics on (fx = fy = width / 2, which is exactly 90 degrees across the width), and TartanAir
documents its pinhole cameras as 90 degree ones. `docs/datasets/tartanair.md` still records the
exact intrinsics as an open point, so `--front-fov` overrides this number rather than hiding it.
"""


def camera_name(camera: AugCamera) -> str:
    """Stable row name of a test camera, safe as a file name and sortable within a family."""
    if camera.model == "ucm":
        return f"ucm_{int(round(camera.fov_deg)):03d}_a{int(round(float(camera.alpha) * 100)):03d}"
    return f"{camera.model}_{int(round(camera.fov_deg)):03d}"


def test_cameras() -> List[AugCamera]:
    """The fixed list of remap test cameras, in report order and without any randomness.

    A UCM camera is only listed when its alpha can image half its field of view at all: beyond
    `ucm_theta_max(alpha)` the projection is no longer injective, there is no focal length that puts
    that angle on the image edge, and `focal_for_fov` would refuse the camera.
    """
    cameras = [AugCamera("pinhole", fov) for fov in PINHOLE_FOVS]
    cameras += [AugCamera("fisheye", fov) for fov in FISHEYE_FOVS]
    for fov in UCM_FOVS:
        for alpha in UCM_ALPHAS:
            if math.radians(fov) / 2.0 < ucm_theta_max(alpha):
                cameras.append(AugCamera("ucm", fov, alpha))
    return cameras


# --- the camera the model predicts --------------------------------------------------------------


def fov_from_fx(
    fx_norm: torch.Tensor,
    camera_model: str,
    alpha: Optional[torch.Tensor] = None,
    beta: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Field of view across the image width in degrees, from fx normalised by the width.

    The image edge sits half a width from the principal point, so its normalised image radius is
    0.5 / fx_norm, and `camera_theta` turns that into the angle of the ray that lands there. Every
    camera model has its own law in there, which is the whole point of going through it rather than
    writing an arc tangent: pinhole atan(rho), equidistant fisheye rho itself, (E)UCM the closed form
    inverse of its projection. This is the expression `train.camera_stats` logs during training.
    """
    rho = 0.5 / fx_norm.clamp_min(1e-6)
    return torch.rad2deg(2.0 * camera_theta(rho, camera_model, alpha, beta))


def intrinsic_views(fxfycxcy: torch.Tensor, camera_model: str) -> torch.Tensor:
    """The predicted intrinsics of one sample as [v, d] float32, with the columns checked.

    One check for both readings of the predicted camera (`predicted_camera` and
    `predicted_camera_per_view`), so a checkpoint that does not carry alpha is refused by both with
    the same sentence instead of by one of them with a column index error.
    """
    values = fxfycxcy.detach().float()
    width = values.shape[-1]
    needed = {"ucm": 5, "eucm": 6}.get(camera_model, 4)
    if width < needed:
        raise ValueError(
            f"the checkpoint predicts {width} intrinsics, the {camera_model} camera model needs "
            f"{needed}. Pass the config of the run with --config so its camera model matches."
        )
    return values.reshape(-1, width)


def predicted_camera(fxfycxcy: torch.Tensor, camera_model: str) -> Tuple[float, Optional[float]]:
    """Field of view in degrees and alpha of one sample, from its predicted intrinsics [v, d].

    The PARAMETERS are averaged over the views first and the mean is converted once, as
    `train.aug_stats` does for its `aug/fov_err_deg` column. This is the reading every number in the
    log of this project was produced with and it does not change, which is what keeps those numbers
    comparable; `predicted_camera_per_view` is the other reading and lives next to it.

    The two agree exactly while the views really do share one camera. Once they do not, they are
    different numbers, because the field of view is not a linear function of alpha: see
    `predicted_camera_per_view` for what the difference is and why both are written out.
    """
    values = intrinsic_views(fxfycxcy, camera_model)
    fx = values[:, 0].mean()
    alpha = values[:, 4].mean() if camera_model in UCM_MODELS else None
    beta = values[:, 5].mean() if camera_model == "eucm" else None
    fov = fov_from_fx(fx[None], camera_model, None if alpha is None else alpha[None],
                      None if beta is None else beta[None])
    return float(fov.item()), (None if alpha is None else float(alpha.item()))


def predicted_camera_per_view(fxfycxcy: torch.Tensor, camera_model: str) -> Dict[str, Optional[float]]:
    """The same sample read the other way round: a field of view per view, averaged afterwards.

    `predicted_camera` averages the parameters and converts the mean once. That is exactly right
    while every view of a scene looks through one lens, and it was, until the model began predicting
    alpha (and beta) per view. `fov(mean of the parameters)` is not `mean of the fields of view`,
    because `camera_theta` is a strongly curved function of alpha: at a focal length around 174
    degrees, two views whose alpha sits 0.05 either side of 0.62 read as 174.2 degrees one way and
    177.3 the other, and 0.10 either side reads as 174.2 against 198.7. A per view model can
    therefore be measured as several degrees off simply by the reduction, which is a property of the
    measurement and not of the checkpoint.

    So both readings are written, always, under names that say which is which, and the one that was
    always there keeps its name and its number. Returned per sample:

    * `fov_pred_per_view`, the mean over the views of the field of view of each view,
    * `fov_view_spread`, how far the views of THIS sample disagree about the field of view,
    * `alpha_view_spread`, the same for alpha, None when the camera model has no alpha.

    The two spreads are over the views INSIDE one sample. They are not the `*_pred_std` columns,
    which are the scatter of the per sample numbers over the samples of a test camera; a model with
    one camera per scene can have a large `fov_pred_std` and a zero `fov_view_spread`, and that is
    the distinction the names carry. `view_spread` is `train.view_spread`, the function behind the
    `camera/*_spread` keys in wandb, so a spread here and a spread there are the same quantity.
    """
    values = intrinsic_views(fxfycxcy, camera_model)
    alpha = values[:, 4] if camera_model in UCM_MODELS else None
    beta = values[:, 5] if camera_model == "eucm" else None
    fov = fov_from_fx(values[:, 0], camera_model, alpha, beta)
    return {
        "fov_pred_per_view": float(fov.mean().item()),
        # One sample at a time, so the scene count is one and the spread is over its views.
        "fov_view_spread": view_spread(fov, 1),
        "alpha_view_spread": None if alpha is None else view_spread(alpha, 1),
    }


# --- the optional refinement of the predicted camera ----------------------------------------------

REFINE_IMAGE_WEIGHT = 0.0
"""Default weight of the photometric term in the benchmark's refinement, and it is zero on purpose.

`scripts/refine_camera.py` states the trap in full: the Gaussians are pixel aligned to the input
views under the PREDICTED camera, so re-rendering those views reproduces the input images however
wrong that camera is. The photometric term is therefore not a measurement of the camera here but an
anchor to wherever the network left it, and a refinement that is meant to MOVE the camera has to run
without it. `--refine-image-weight` can switch it back on for a control run.
"""


def refine_scene(result, camera_model: str, config, height: int, width: int, name: str) -> RefineScene:
    """The frozen scene of one forward pass, in the form `training/camera_refine.py` works on.

    The same conversion `scripts/refine_camera.py` does for a checkpoint: the model predicts
    intrinsics normalised by the image size, the refinement and its residual live in pixels. Only the
    INPUT views are taken, because they are the ones the Gaussians were built from and the ones whose
    images the refinement compares against.
    """
    fxfycxcy = result.fxfycxcy_input[0].detach().float().clone()
    fxfycxcy[:, 0] *= width
    fxfycxcy[:, 1] *= height
    fxfycxcy[:, 2] *= width
    fxfycxcy[:, 3] *= height
    pc = result.gaussians[0]
    batch_idx = torch.zeros(1, 1, dtype=torch.long, device=result.input_idx.device)
    images = result.image[batch_idx, result.input_idx][0].detach().float()
    return RefineScene(
        xyz=pc._xyz.detach().float(),
        features=pc.get_features.detach().float(),
        scaling=pc._scaling.detach().float(),
        rotation=pc._rotation.detach().float(),
        opacity=pc._opacity.detach().float(),
        sh_degree=int(config.model.gaussians.sh_degree),
        c2w=result.c2w_input[0].detach().float(),
        fxfycxcy=fxfycxcy,
        images=images.clamp(0, 1),
        camera_model=camera_model,
        near_plane=float(config.model.get("near_plane", 0.2)),
        tile_mode=str(config.model.get("geer_tile_mode", "pbf")),
        name=name,
    )


class SourceLineCache:
    """`TartanAirDataset._source_lines`, memoised per source frame for the whole run.

    The detection on a sharp frame costs about a second and does not depend on the camera, which is
    the seam `training/line_cache.py` is built on; the benchmark asks for the very same frames once
    per test camera, so without this the fifteen cameras would pay fifteen times for one detection.
    Installed over the bound method of the dataset instance and only when `--refine` is on.
    """

    def __init__(self, inner) -> None:
        self.inner = inner
        self.store: Dict[Tuple[object, object, object], Tuple[np.ndarray, int]] = {}
        # The resolutions the detections actually came back in, so the report can state the one
        # thing that decides their worth instead of assuming it, see `source_lines`.
        self.sizes: set = set()

    def __call__(self, record, frame_idx, frame, cache):
        if record is None or frame_idx is None:
            found = self.inner(record, frame_idx, frame, cache)
            self.sizes.add(int(found[1]))
            return found
        key = (record.archive_path, record.name, int(frame_idx))
        if key not in self.store:
            self.store[key] = self.inner(record, frame_idx, frame, cache)
        self.sizes.add(int(self.store[key][1]))
        return self.store[key]


def source_lines(dataset, sample: Sample, frames, cameras: Sequence[AugCamera], images, valid, input_idx):
    """The lines of the input views, found on the source frames and mapped into the test camera.

    This is the loader's own default path, `TartanAirDataset._detect_lines_on_source`, called rather
    than copied: the detector runs on the sharp `lcam_fish` frame the benchmark holds anyway and
    `camera_augmentation.map_fisheye_pixels` places the pixels it found in the drawn camera
    analytically, by unprojecting with the known equidistant source law and reprojecting with the
    test camera's own.

    Detecting on the images the model sees instead would not be a smaller version of this, it would
    be a different measurement. `DEFAULT_LINE_NATIVE_SIZE` has the table: at 256 pixels the
    detector's endpoint noise is larger in angle than the signal, the residual at the operating
    point this model sits at is LOWER than at the true camera, and its gradient pushes the field of
    view away from the truth. A refinement fed from there would measure the blur of a
    reconstruction and not the camera, and would most likely report that refinement does not help.

    The two settings that make it the sharp path are checked rather than assumed, because deleting
    either one leaves a run that still says "lines from the source frames" in its report while
    quietly detecting at the loader's training compromise of 512 pixels or reading a cache built at
    one. `main` sets both; this is what stops that from being silently undone.
    """
    if int(getattr(dataset, "line_native_size", 0)) != 0:
        raise RuntimeError(
            f"the refinement detects on the full source frame, but the dataset is set to resize it "
            f"to {dataset.line_native_size} px first. See DEFAULT_LINE_NATIVE_SIZE for why that "
            "resolution decides whether the residual points towards the true camera or away."
        )
    if getattr(dataset, "line_cache_dir", None):
        raise RuntimeError(
            "a line cache is configured, and its lines carry the resolution the cache was built "
            "with, which would undo the full resolution detection without changing the report."
        )
    record = dataset.trajectories[sample.trajectory]
    views = int(images.shape[0])
    data_mask = None if valid is None else valid.expand(views, -1, -1, -1).cpu()
    # One camera per view, which is the list the loader's own detector takes: it maps the source
    # pixels into the image of the camera THAT view was drawn with, and a single camera would be a
    # silent lie the moment the views stop sharing one. The caller passes the cameras of the pass,
    # so the repeated list of the one camera case is built where the pass is built and not here.
    found = dataset._detect_lines_on_source(
        images, data_mask, frames, list(cameras), record, sample.frames
    )
    # The gather, and it has to be a gather: with `training.random_split` the input views are a
    # random, non contiguous subset, so a prefix slice would line up the lines of one view with the
    # images of another. That is the failure `tests/test_line_opt.py` calls the classic way to build
    # a loss that looks plausible and teaches nothing.
    return found["line_pixels"][input_idx.detach().cpu()]


def refined_intrinsics(fxfycxcy: torch.Tensor, outcome: RefineResult) -> torch.Tensor:
    """`fxfycxcy` [..., d] with the refinement applied to it, same shape, same units.

    The refinement moves one scalar, the focal length of the scene, so what it produces is a FACTOR
    on the focal length it started from. A factor is unitless, which is what lets the very same
    function correct the normalised intrinsics `predicted_camera` reads and the pixel intrinsics the
    target views were rendered with. cx and cy are not refined and alpha only moves when the caller
    unfroze it, so both are carried over untouched.

    One function for both uses, deliberately: the camera the refined field of view is read from and
    the camera the refined image is rendered with have to be the one camera, or the two refined
    columns would describe different cameras and could not be read next to each other.

    With a refinement of zero steps the factor is exactly one, because the offset enters as exp(0)
    and the mean of the unchanged column is the same float as the mean it is divided by. Multiplying
    by that one changes no bit, which is what makes `--refine-steps 0` an exact null operation all
    the way through to the rendering.
    """
    initial = outcome.initial_fxfycxcy[..., 0].float().mean()
    factor = outcome.fxfycxcy[..., 0].float().mean() / initial.clamp_min(1e-12)
    refined = fxfycxcy.detach().float().clone()
    refined[..., 0] = refined[..., 0] * factor.to(refined.device)
    refined[..., 1] = refined[..., 1] * factor.to(refined.device)
    # alpha is frozen by default; writing it back only when it really moved keeps the zero step case
    # exact, since a mean over the views is not guaranteed to return the value it averaged.
    if refined.shape[-1] > 4 and outcome.fxfycxcy.shape[-1] > 4 and not torch.equal(
        outcome.fxfycxcy[..., 4], outcome.initial_fxfycxcy[..., 4]
    ):
        refined[..., 4] = outcome.fxfycxcy[..., 4].float().mean().to(refined.device)
    return refined


def refine_prediction(
    result,
    camera_model: str,
    config,
    *,
    steps: int,
    image_weight: float,
    log_f_limit: float = DEFAULT_LOG_F_LIMIT,
    line_pixels: Optional[torch.Tensor] = None,
    detect_size: int = DEFAULT_DETECT_SIZE,
    name: str = "",
) -> Tuple[float, RefineResult]:
    """The field of view of one sample after the camera of its scene has been refined.

    The refinement moves one scalar, the focal length of the scene (alpha stays frozen, see
    `refine_camera`), so what it returns is a FACTOR on the predicted focal length. `refined_intrinsics`
    applies that factor to the very intrinsics `predicted_camera` reads, and the field of view is then
    computed by that same function. Two things follow, and both are deliberate:

    * a refinement of zero steps reproduces the predicted number exactly, bit for bit, because the
      factor is exactly one and multiplying by it changes no float,
    * the refined and the unrefined field of view are read with one formula on one set of views, so
      the difference between the two columns is the refinement and nothing else.

    `line_pixels` [v_input, n, K, 2] are the lines of the input views, and on the remap camera set
    they come from `source_lines`, that is from the real source frames. Without them the fallbacks
    are the loader's own lines when the dataset detected any and a detection on renders of the input
    views otherwise, which is what the `front` camera set gets because it has no sharp source frame
    to map from. The difference is not cosmetic, see `source_lines`.
    """
    if result.fxfycxcy.device.type != "cuda":
        raise RuntimeError(
            "--refine renders the input views through 3DGEER, which runs on CUDA only, but this run "
            f"is on {result.fxfycxcy.device.type}. Run the benchmark on a GPU or leave --refine off."
        )
    scene = refine_scene(result, camera_model, config, int(result.image.shape[-2]),
                         int(result.image.shape[-1]), name)
    if line_pixels is None:
        lines = result.get("input_line_pixels", None)
        line_pixels = (
            lines[0] if lines is not None else detect_scene_lines(scene, detect_size=detect_size)
        )
    line_pixels = line_pixels.detach().float().to(scene.device)
    outcome = refine_camera(
        scene,
        line_pixels=line_pixels,
        steps=int(steps),
        image_weight=float(image_weight),
        log_f_limit=float(log_f_limit),
        progress=None,
    )

    fov, _ = predicted_camera(refined_intrinsics(result.fxfycxcy, outcome), camera_model)
    return fov, outcome


# --- the scoring mask ---------------------------------------------------------------------------

MASK_MODES = ("circle", "valid", "full")


def scoring_mask(
    valid: Optional[torch.Tensor], fxfycxcy_px: torch.Tensor, h: int, w: int, mode: str
) -> Optional[torch.Tensor]:
    """The pixels every checkpoint is scored on, [n, 1, h, w] or None, one row per test camera.

    `n` is one when the whole sample was drawn with one camera and one per VIEW once the views were
    drawn with cameras of their own (`--mixed-cameras`), because the validity region and the image
    circle are then properties of the view and no longer of the sample. `target_views_mask` is what
    puts the rows on the views that are actually rendered.

    It depends on the TEST camera only, never on what a model predicted, which is what makes PSNR
    and SSIM of two models comparable at all. `valid` is the remap's own validity mask, 1 where the
    source fisheye really covered the pixel.

    * "circle" intersects it with the circle spanning the image width, the reference area
      `evaluate.image_circle_disc` defines for the cross model comparison. A wide camera fills
      roughly that circle anyway; a narrow pinhole loses its corners, which is the price of scoring
      a 60 degree and a 195 degree camera on the same shape.
    * "valid" is the remap mask alone, so a pinhole keeps its corners.
    * "full" scores every pixel, which only makes sense for data that fills its frame.
    """
    if mode not in MASK_MODES:
        raise ValueError(f"unknown mask mode {mode!r}, use one of {', '.join(MASK_MODES)}")
    if mode == "full":
        return None
    if mode == "valid":
        return valid
    # One row per camera handed in, which is one row for the sample and one row per view in the
    # mixed camera mode; a [4] vector is the single camera case written the way it always was.
    disc = evaluate.image_circle_disc(fxfycxcy_px.reshape(-1, int(fxfycxcy_px.shape[-1])), h, w)
    return disc if valid is None else valid * disc


def target_views_mask(
    mask: Optional[torch.Tensor], target_idx: torch.Tensor
) -> Optional[torch.Tensor]:
    """The scoring mask of the views that are really rendered, gathered out of the per view mask.

    `scoring_mask` builds one row per test camera of the sample. The render and the target images
    cover the TARGET views only, a subset of the views that the model draws itself (`target_idx`),
    so the rows have to be gathered onto exactly those views before anything is scored. It has to
    be a gather and not a prefix slice for the reason `source_lines` gives for the lines: the target
    views are not the first ones.

    With one camera for the whole sample every row is the same mask and the gather changes no
    number, which is why it runs in both modes rather than only in the mixed one.
    """
    if mask is None or int(mask.shape[0]) == 1:
        return mask
    return mask[target_idx[0].detach().to(mask.device)]


# --- deterministic frame selection ----------------------------------------------------------------


@dataclass(frozen=True)
class Sample:
    """One evaluated scene: which trajectory and which frames of it, chosen once per run."""

    trajectory: int
    frames: Tuple[int, ...]


def select_samples(
    trajectory_lengths: Sequence[int], count: int, num_views: int, span: int, seed: int
) -> List[Sample]:
    """`count` samples drawn from a seed alone, so every checkpoint sees identical frames.

    Trajectories are visited in a shuffled order and then round robin, so a small `count` still
    spreads over the environment instead of taking the first trajectory only. Within a trajectory the
    frames are `num_views` evenly spaced indices over `span` frames, the eval rule of
    `TartanAirDataset`, placed at a start the generator picks.

    The generator is created here and never touched elsewhere, so the result depends on the seed, the
    trajectory lengths and nothing else. It is explicitly independent of the test camera, so a sample
    shows the same scene through all of them.
    """
    usable = [i for i, length in enumerate(trajectory_lengths) if length >= num_views]
    if not usable:
        raise ValueError(
            f"no trajectory has the {num_views} frames a sample needs "
            f"(longest is {max(trajectory_lengths) if trajectory_lengths else 0})"
        )
    rng = np.random.default_rng(int(seed))
    order = [usable[i] for i in rng.permutation(len(usable))]

    samples: List[Sample] = []
    for step in range(int(count)):
        trajectory = order[step % len(order)]
        length = int(trajectory_lengths[trajectory])
        reach = max(num_views - 1, min(int(span), length - 1))
        start = int(rng.integers(0, length - reach)) if length - reach > 0 else 0
        frames = tuple(int(start + offset) for offset in np.linspace(0, reach, num_views, dtype=int))
        samples.append(Sample(trajectory, frames))
    return samples


# --- one test camera per view -------------------------------------------------------------------

MIXED_SEED_SALT = 20261130
"""Second word of the seed the mixed camera assignment is drawn from, and it is a constant.

The assignment has to be pinned as hard as the frames are, or two runs of one checkpoint would not
produce the same table, and it has to be pinned SEPARATELY from them, or switching the option on
would move the frames and a mixed run could no longer be compared against the plain run of the same
seed. `np.random.default_rng([seed, MIXED_SEED_SALT])` is a different stream of the same seed, so
both hold: `--seed` still decides everything, and `select_samples` draws from `default_rng(seed)`
exactly as it did before this option existed.
"""


def mixed_assignment(
    num_cameras: int, num_samples: int, num_views: int, seed: int
) -> List[Tuple[int, ...]]:
    """Which test camera every view of every sample is drawn with, as indices into the camera list.

    Drawn from the seed and from nothing else (`MIXED_SEED_SALT`), so two runs of one checkpoint,
    and a run of two checkpoints, see the identical mixture. The returned assignment is written into
    `summary.txt` per sample and per view, because a row of the table cannot be read afterwards
    without knowing which views went into it.

    The stream is a concatenation of whole permutations of the camera list, chopped into blocks of
    `num_views`. Two properties follow and both are the reason for it rather than drawing each view
    independently:

    * every camera is used equally often, up to one, so no row of the table ends up resting on one
      estimate while another rests on ten,
    * the views inside a sample are different cameras, which is what gives a per view camera head
      something to separate at all. Two exceptions and both are visible in the report: a block
      that straddles the end of a permutation can repeat one camera, and a run with fewer cameras
      than a sample has views must repeat, since the sample cannot hold that many distinct ones.

    Lengthening the run only appends: the assignment of sample `n` does not depend on `num_samples`,
    so a run with more samples contains the smaller run.
    """
    if int(num_cameras) < 1:
        raise ValueError("the mixed camera mode needs at least one test camera to draw from")
    if int(num_views) < 1:
        raise ValueError("a sample has at least one view")
    rng = np.random.default_rng([int(seed), MIXED_SEED_SALT])
    pool: List[int] = []
    needed = int(num_samples) * int(num_views)
    while len(pool) < needed:
        pool.extend(int(index) for index in rng.permutation(int(num_cameras)))
    return [
        tuple(pool[step * int(num_views): (step + 1) * int(num_views)])
        for step in range(int(num_samples))
    ]


def remap_sample(
    frames: Sequence[np.ndarray], cameras: Sequence[AugCamera], size: int, supersample: int
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Every view of one sample through ITS OWN test camera, one camera per frame.

    Returns the images [v, 3, size, size], the validity mask [v, 1, size, size] and the intrinsics
    [v, 4] in pixels, one row per view throughout, whether or not the cameras differ.

    This is `TartanAirDataset._augmented_views` on its per view branch, the same expression for the
    same reason: `remap_views` is called per frame rather than generalised, so the tables it builds
    and the resampling it does are the tested ones. `_remap_tables` is memoised, so a sample whose
    views share a camera builds one table and pays nothing for going through here.
    """
    if len(cameras) != len(frames):
        raise ValueError(
            f"one camera per view: {len(frames)} frames against {len(cameras)} cameras"
        )
    remapped = [
        remap_views([frame], camera, int(size), int(supersample))
        for frame, camera in zip(frames, cameras)
    ]
    images = torch.cat([item[0] for item in remapped], dim=0)
    valid = torch.cat([item[1] for item in remapped], dim=0)
    intr_px = torch.stack([item[2] for item in remapped], dim=0)
    return images, valid, intr_px


def sample_passes(
    cameras: Sequence[AugCamera],
    names: Sequence[str],
    mixture: Optional[Sequence[Tuple[int, ...]]],
    sample_number: int,
    num_views: int,
) -> List[Tuple[List[AugCamera], List[str]]]:
    """The forward passes of one sample: the camera of every view and the row every view belongs to.

    Without a mixture this is the benchmark as it always was: one pass per test camera, every view
    of the pass drawn with that camera, and the pass is one scene of one camera whose single record
    goes into that camera's row.

    With a mixture there is ONE pass for the sample and every view is drawn with its own test
    camera, so the pass is a scene of many cameras and every rendered view scores a record of its
    own into the row of the camera IT was drawn with. That is the whole point of the mode: a
    benchmark whose scenes each have one camera can show what a per view camera head costs in the
    one camera case and can never show what it is for.
    """
    if mixture is None:
        return [([camera] * int(num_views), [name] * int(num_views))
                for camera, name in zip(cameras, names)]
    chosen = mixture[int(sample_number)]
    return [([cameras[index] for index in chosen], [names[index] for index in chosen])]


# --- the run ---------------------------------------------------------------------------------------

CSV_FIELDS = [
    "camera",
    "camera_model",
    "fov_true",
    "fov_pred_mean",
    "fov_pred_std",
    "fov_err",
    "fov_pass",
    "alpha_true",
    "alpha_pred_mean",
    "alpha_pred_std",
    "alpha_err",
    "psnr",
    "ssim",
    "mse",
    "mask_fraction",
    "RPA@5",
    "RPA@15",
    "RPA@30",
    "n_samples",
    "n_finite_fov",
    "n_finite_psnr",
    # --- the per view reading, appended 2026-11-30 and never mixed into the columns above --------
    "fov_pred_mean_per_view",
    "fov_err_per_view",
    "fov_view_spread",
    "alpha_view_spread",
]
"""Columns of `cameras.csv`, in this order. Appending is allowed, reordering breaks every reader.

The last four are the per view reading of the predicted camera and the spread it rests on, and they
are appended for exactly that reason: `fov_pred_mean`, `fov_err` and everything before them are
unchanged, so every number this project has logged stays reproducible and every reader written
against the old schema keeps working.

* `fov_err` averages the predicted PARAMETERS over the views of a sample and converts the mean once
  (`predicted_camera`). `fov_err_per_view` converts EVERY VIEW and averages the fields of view
  (`predicted_camera_per_view`). The two agree exactly on a scene whose views share one camera and
  part once alpha differs between them, because the field of view is a curved function of alpha.
  A model that predicts a camera per view can therefore look several degrees off in `fov_err` by
  the reduction alone, and the two columns side by side are what tells that apart from a real bias.
* `fov_view_spread` and `alpha_view_spread` are the standard deviation over the VIEWS OF ONE SAMPLE,
  averaged over the samples. They are not `fov_pred_std` and `alpha_pred_std`, which are the scatter
  over the SAMPLES of a test camera. A one camera per scene model has `fov_view_spread` exactly zero
  whatever its `fov_pred_std` is, and that is the number to look at before reading anything into the
  gap between the two error columns.

Under `--mixed-cameras` the same columns are filled by the same expressions, read over one view at a
time instead of over a scene, and that is what keeps them right there. A record is one rendered
view, so `fov_err` and `fov_err_per_view` are the same number again, both of them the error of a
single estimate against the camera that view really had; `n_samples` counts estimates; the two
spreads stay the spread of the SCENE the estimate came from, since a single view has none, and the
summary prints the spread of the TRUE fields of view next to them as the scale to read them
against. What must never happen there is the obvious reduction, a mean of the predicted parameters
over the views of a mixed sample against a mean of the true fields of view: both means belong to no
camera, and a perfect estimator reads as degrees off. `tests` pins that a perfect estimator reads
zero, see `test_a_perfect_estimator_measures_zero_error_on_mixed_cameras`.

`psnr`, `ssim`, `mse` and `mask_fraction` are the one rendered view there, scored on that view's own
mask, so they belong to the camera of the row like the rest. The three `RPA@` columns are the
exception and cannot be made per view at all: a pose metric is a property of the SCENE, so every
estimate of a sample carries the pose metric of that whole sample and a row averages it over the
scenes its estimates came from. It is the same number it always was, attributed differently, and it
is the one column of a mixed row that is not about that row's camera alone.

Two names are read wrong there if they are read by their docstring above. `fov_pred_std` and
`alpha_pred_std` are the scatter over whatever a record is, so in a mixed run they are the scatter
over the single view ESTIMATES of a camera and not over samples; a row with two estimates has a
standard deviation of two numbers. And `n_samples` counts those estimates. The names are kept
because moving a column of this schema breaks every reader of every run in the log, and the
summary says what they count in that mode instead.
"""

MIXED_FIELDS = ["camera_mix"]
"""The column that says a row came from `--mixed-cameras`, written only by such a run.

Without it the mode is not recoverable from the file, and a row of a mixed run must not be
compared against a row of a plain one. Two reasons, and the second is the one that bites quietly:

* a plain row is one camera over whole SCENES, a mixed row is one camera over single VIEW
  estimates of it, so `n_samples`, the two standard deviations and the spreads count different
  things,
* `psnr` is not even the same statistic. A plain row is `-10 log10` of the mse averaged over the
  rendered views of a scene, a mixed row is the mean of the per view psnr, and by Jensen the
  second is the larger of the two for the identical images. Differencing them reports a gain made
  of the reduction. Measured on the stubbed benchmark: the very same prediction read up to 0.522
  dB apart between the two modes.

So `_baseline_index` refuses a `--baseline-csv` from the other mode outright rather than printing
a difference table of two different quantities. A plain run carries no such column, which is
right: a file written before this option existed and a plain file written after it are the same
thing and have to compare.
"""

REFINE_FIELDS = [
    "fov_pred_refined",
    "fov_err_refined",
    "psnr_refined",
    "ssim_refined",
    "n_finite_psnr_refined",
    "circle_drawn",
    "circle_drawn_refined",
    "psnr_rebuilt",
    "ssim_rebuilt",
    "n_finite_psnr_rebuilt",
]
"""The extra columns of a `--refine` run, appended after `CSV_FIELDS`.

The first pair is the camera after the refinement, the second is what the target views look like
when they are rendered with that camera (`rescore_refined`), measured against the same target
images on the same pixels as `psnr` and `ssim`. The pair next to the pair is the whole point: a
field of view error that falls while the psnr falls too means something quite different from both
of them improving, and only the second pair can tell the two apart.

`n_finite_psnr_refined` is what keeps that pair a pair. Each column drops its own unusable samples
(`_finite`), so a camera whose second render fails on most samples would average `psnr_refined`
over the few that survived and show a gain made entirely of dropped samples. Measured on a
constructed row: psnr 17.33 over three samples against psnr_refined 26.50 over one, a gain of
9.2 dB out of nothing. The count is therefore a column of its own, `unstable_rows` reads it, and a
row where it falls short of `n_finite_psnr` is warned about by name.

`circle_drawn` and `circle_drawn_refined` are a diagnostic and not part of any metric: the share of
the image circle, the reference area of the circle mask, that the camera a view was RENDERED with
can image at all, before and after the refinement (`drawable_circle_share`). A wider camera has
more frame to fill and a (E)UCM camera can lose the rim of the circle entirely, so a difference in
`psnr_refined` can come from the area rather than from the fit. These two columns say which,
instead of leaving a reader to guess.

`psnr_rebuilt` and `ssim_rebuilt` are the third pass and the open question itself
(`rebuild_with_refined`): the same images through the model a second time with the refined camera
substituted for the predicted one, so the scene is BUILT with it rather than only rendered with it.
`psnr_refined` carries a fixed cost of one to two decibel that belongs to the frozen scene and not
to the camera, so it cannot answer whether the better camera is a better reconstruction; this pair
can. `psnr_rebuilt` above `psnr` says the refined camera is a gain, at or below it says the refined
field of view is a number and not a product.

`n_finite_psnr_rebuilt` is there for the reason `n_finite_psnr_refined` is: the third pass can fail
on samples the first one survived, and a mean over the survivors would show a gain made of the
dropped samples. `unstable_rows` reads it like the other two.

They are written ONLY when the refinement ran. An empty column written always would already be a
change of the file, header included, and the whole point of the option being opt in is that a run
without it produces the same bytes it produced before the option existed.
"""

FLOAT_FORMAT = {
    "fov_true": "{:.4f}",
    "fov_pred_mean": "{:.4f}",
    "fov_pred_std": "{:.4f}",
    "fov_err": "{:.4f}",
    "alpha_true": "{:.6f}",
    "alpha_pred_mean": "{:.6f}",
    "alpha_pred_std": "{:.6f}",
    "alpha_err": "{:.6f}",
    # The formats of their per parameter counterparts, so the two readings of one row can be
    # subtracted by eye without a reader having to notice a change of precision.
    "fov_pred_mean_per_view": "{:.4f}",
    "fov_err_per_view": "{:.4f}",
    "fov_view_spread": "{:.4f}",
    "alpha_view_spread": "{:.6f}",
    "psnr": "{:.4f}",
    "ssim": "{:.6f}",
    "mse": "{:.8f}",
    "mask_fraction": "{:.6f}",
    "RPA@5": "{:.6f}",
    "RPA@15": "{:.6f}",
    "RPA@30": "{:.6f}",
    "fov_pred_refined": "{:.4f}",
    "fov_err_refined": "{:.4f}",
    # The same formats their unrefined counterparts use, so the two columns of a pair can be
    # subtracted by eye and by a reader that was written against the old ones.
    "psnr_refined": "{:.4f}",
    "ssim_refined": "{:.6f}",
    "circle_drawn": "{:.6f}",
    "circle_drawn_refined": "{:.6f}",
    # And the same again for the rebuilt pair, so all three psnr columns of a row can be read
    # against one another without a reader having to know which one it is looking at.
    "psnr_rebuilt": "{:.4f}",
    "ssim_rebuilt": "{:.6f}",
}


def _finite(values: Sequence[Optional[float]]) -> List[float]:
    """The values a mean may be taken over, which is every one that is neither None nor NaN nor inf.

    Dropping the others is right, an unstable sample must not turn a whole row into NaN, but it is
    only honest if the drop is visible: a checkpoint that diverges on three of ten samples would
    otherwise be averaged over its seven good ones and look better than one that survives all ten.
    `n_finite_fov` and `n_finite_psnr` therefore count what actually went into the means, and
    `summary_text` warns whenever that count is below `n_samples`.
    """
    return [float(v) for v in values if v is not None and math.isfinite(v)]


def _count(row: Dict[str, object], key: str) -> str:
    """A per camera count of a refinement, or a question mark when the run did not record it.

    Never the sample count as a stand in. The block these feed is there to say how much of the
    refinement really happened, so a missing number has to look missing.
    """
    value = row.get(key)
    return "?" if value is None else str(int(value))


def _total(rows: Sequence[Dict[str, object]], key: str) -> str:
    """The same over every row, and unknown as soon as one row did not record it."""
    values = [row.get(key) for row in rows]
    return "?" if any(value is None for value in values) else str(sum(int(v) for v in values))


def _mean(values: Sequence[Optional[float]]) -> float:
    finite = _finite(values)
    return float(np.mean(finite)) if finite else float("nan")


def _weighted_mean(
    values: Sequence[Optional[float]], weights: Optional[Sequence[float]] = None
) -> float:
    """The mean of the usable values, weighted, and literally `_mean` when there are no weights.

    The head numbers of `summary.txt` are means over the ROWS of the table, and a row is a test
    camera. That is right while every row rests on the same number of scored scenes, which is what
    a run with one camera per sample has, and it is wrong as soon as the rows do not: with
    `--mixed-cameras` a row can rest on two estimates and the next on five, and the field of view
    error spans tens of degrees across the cameras, so an unweighted mean moves by more than the
    five degree criterion depending on how the mixture happened to fall. Weighted by `n_samples`
    the head number is the mean error over the ESTIMATES, which is the quantity the criterion is
    about and the quantity that does not move when a camera gets one estimate more.

    `weights` is None for a plain run and the call then goes through `_mean` unchanged, bit for
    bit, which is what keeps that file the file it was. The two agree mathematically on equal
    weights anyway; going through the same function means they agree on the last bit as well.
    """
    if weights is None:
        return _mean(values)
    pairs = [
        (float(value), float(weight))
        for value, weight in zip(values, weights)
        if value is not None and math.isfinite(float(value)) and float(weight) > 0.0
    ]
    total = sum(weight for _, weight in pairs)
    if total <= 0.0:
        return float("nan")
    return float(sum(value * weight for value, weight in pairs) / total)


def _std(values: Sequence[Optional[float]]) -> float:
    finite = _finite(values)
    return float(np.std(finite)) if finite else float("nan")


def summarise_camera(camera: AugCamera, name: str, records: List[Dict[str, float]]) -> Dict[str, object]:
    """One CSV row out of the per sample records of a single test camera."""
    fov_true = float(camera.fov_deg)
    alpha_true_value = true_alpha(camera)
    fov_pred = [r["fov_pred"] for r in records]
    alpha_pred = [r["alpha_pred"] for r in records if r["alpha_pred"] is not None]
    psnr = [r["psnr"] for r in records]
    fov_err = _mean([abs(value - fov_true) for value in _finite(fov_pred)])
    alpha_err = _mean([abs(value - alpha_true_value) for value in _finite(alpha_pred)])
    mse = _mean([r["mse"] for r in records])
    row: Dict[str, object] = {
        "camera": name,
        "camera_model": camera.model,
        "fov_true": fov_true,
        "fov_pred_mean": _mean(fov_pred),
        "fov_pred_std": _std(fov_pred),
        "fov_err": fov_err,
        "fov_pass": int(math.isfinite(fov_err) and fov_err <= FOV_LIMIT_DEG),
        "alpha_true": alpha_true_value,
        "alpha_pred_mean": _mean(alpha_pred),
        "alpha_pred_std": _std(alpha_pred),
        "alpha_err": alpha_err,
        "psnr": _mean(psnr),
        "ssim": _mean([r["ssim"] for r in records]),
        "mse": mse,
        "mask_fraction": _mean([r["mask_fraction"] for r in records]),
        "RPA@5": _mean([r["RPA@5"] for r in records]),
        "RPA@15": _mean([r["RPA@15"] for r in records]),
        "RPA@30": _mean([r["RPA@30"] for r in records]),
        "n_samples": len(records),
        # How many samples the field of view and the PSNR mean really rest on, see `_finite`.
        "n_finite_fov": len(_finite(fov_pred)),
        "n_finite_psnr": len(_finite(psnr)),
    }
    # The other reading of the very same predictions, see `predicted_camera_per_view` and
    # CSV_FIELDS. Built from its own record keys and written into its own columns, so nothing above
    # this line can move: on a scene whose views share one camera the two readings are the same
    # number, and where they are not, the pair is the measurement of the difference.
    fov_per_view = [r.get("fov_pred_per_view") for r in records]
    row["fov_pred_mean_per_view"] = _mean(fov_per_view)
    row["fov_err_per_view"] = _mean([abs(value - fov_true) for value in _finite(fov_per_view)])
    # Spread over the views INSIDE a sample, averaged over the samples, and not to be confused with
    # `fov_pred_std` and `alpha_pred_std` three lines up, which are the scatter over the samples.
    row["fov_view_spread"] = _mean([r.get("fov_view_spread") for r in records])
    row["alpha_view_spread"] = _mean([r.get("alpha_view_spread") for r in records])
    # Only a refined run carries these, and only then do they reach the file, see REFINE_FIELDS.
    fov_refined = [r.get("fov_refined") for r in records]
    if any(value is not None for value in fov_refined):
        row["fov_pred_refined"] = _mean(fov_refined)
        row["fov_err_refined"] = _mean([abs(value - fov_true) for value in _finite(fov_refined)])
        # The image after the refinement, scored on the same pixels as `psnr` and `ssim` above, see
        # `rescore_refined`. Written whenever the refinement ran, so that the four refined columns
        # are either all there or all absent and `csv_fields` has one condition and not two.
        psnr_refined = [r.get("psnr_refined") for r in records]
        row["psnr_refined"] = _mean(psnr_refined)
        row["ssim_refined"] = _mean([r.get("ssim_refined") for r in records])
        # How many samples that mean really rests on. `psnr` and `psnr_refined` are one comparison
        # only while both run over the same samples, so this is a column of the table and a
        # condition in `unstable_rows`, not a remark: a column that drops the samples where the
        # second render failed would show a gain made of the dropped samples, see REFINE_FIELDS.
        row["n_finite_psnr_refined"] = len(_finite(psnr_refined))
        # The diagnostic pair, see REFINE_FIELDS. Both are shares of one area, so the mean over the
        # samples is the number to report.
        row["circle_drawn"] = _mean([r.get("circle_drawn") for r in records])
        row["circle_drawn_refined"] = _mean([r.get("circle_drawn_refined") for r in records])
        # The third pass: the scene built with the refined camera instead of rendered with it, see
        # `rebuild_with_refined`. Written under the same condition as the four columns above, so the
        # refined block of a row stays all there or all absent and `csv_fields` keeps one condition.
        psnr_rebuilt = [r.get("psnr_rebuilt") for r in records]
        row["psnr_rebuilt"] = _mean(psnr_rebuilt)
        row["ssim_rebuilt"] = _mean([r.get("ssim_rebuilt") for r in records])
        row["n_finite_psnr_rebuilt"] = len(_finite(psnr_rebuilt))
        # Not CSV columns, numbers `summary_text` needs: how many samples the refinement had any
        # line to work with (on the rest it could not move the camera and did not try), and how
        # many ended up pinned at the focal length trust region instead of converging.
        row["n_refine_lined"] = sum(1 for r in records if int(r.get("refine_lines", 0)) > 0)
        row["n_refine_limited"] = sum(1 for r in records if int(r.get("refine_hit_limit", 0)))
    return row


def csv_fields(rows: List[Dict[str, object]]) -> List[str]:
    """The columns these rows are written with: the fixed schema, plus whichever block is present.

    The two optional blocks cannot occur together, `--refine` and `--mixed-cameras` refuse one
    another, so the order between them never comes up; what matters is that both sit behind
    `CSV_FIELDS` and that a run with neither writes `CSV_FIELDS` and nothing else.
    """
    if rows and all(field in rows[0] for field in REFINE_FIELDS):
        return CSV_FIELDS + REFINE_FIELDS
    if rows and all(field in rows[0] for field in MIXED_FIELDS):
        return CSV_FIELDS + MIXED_FIELDS
    return CSV_FIELDS


def unstable_rows(rows: List[Dict[str, object]]) -> List[Dict[str, object]]:
    """The rows whose means rest on fewer samples than the row claims to have scored.

    The refined psnr counts here too, and it has to: it is the one column whose samples can fail on
    their own, because the second render runs at a camera the forward pass never used. A row that
    averaged it over one sample out of three while `psnr` averaged over all three would otherwise
    report a gain of nine decibels made entirely of the samples it dropped. The rebuilt psnr is the
    same hazard once more removed, since its whole forward pass runs at that camera. Both are absent
    on a plain row, where the stand in is the full count and the condition is therefore never true.
    """
    return [
        row
        for row in rows
        if int(row["n_finite_fov"]) < int(row["n_samples"])
        or int(row["n_finite_psnr"]) < int(row["n_samples"])
        or int(row.get("n_finite_psnr_refined", row["n_samples"])) < int(row["n_samples"])
        or int(row.get("n_finite_psnr_rebuilt", row["n_samples"])) < int(row["n_samples"])
    ]


def write_csv(path: str, rows: List[Dict[str, object]], fields: Optional[Sequence[str]] = None) -> None:
    columns = list(CSV_FIELDS if fields is None else fields)
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {key: FLOAT_FORMAT.get(key, "{}").format(row[key]) for key in columns}
            )


def _baseline_index(path: Optional[str], mixed: bool = False) -> Dict[str, Dict[str, str]]:
    """The baseline rows by camera name, refusing a baseline from the other camera mode."""
    if not path:
        return {}
    if not os.path.isfile(path):
        raise FileNotFoundError(f"--baseline-csv not found: {path}")
    with open(path, "r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        index = {row["camera"]: row for row in reader if row.get("camera")}
        columns = list(reader.fieldnames or [])
    # The two camera modes are not one measurement, see MIXED_FIELDS, and the difference is not
    # visible in any number of the file. Refused rather than warned about: a difference table is
    # read as a verdict, and the workflow that produces this pair is the obvious one, a mixed run
    # against the plain baseline that is already in the log.
    baseline_mixed = all(field in columns for field in MIXED_FIELDS)
    if baseline_mixed != bool(mixed):
        kinds = ("one camera per sample", "one camera per view")
        raise ValueError(
            f"--baseline-csv is a {kinds[baseline_mixed]} run and this is a "
            f"{kinds[bool(mixed)]} run. A row of the one is a camera over whole scenes and a row "
            "of the other is a camera over single view estimates, and psnr is not even the same "
            "statistic in the two (see MIXED_FIELDS), so the difference table would compare two "
            "different quantities. Compare against a baseline from the same mode"
        )
    return index


def summary_text(
    rows: List[Dict[str, object]],
    header: Dict[str, object],
    baseline_csv: Optional[str],
    samples: Optional[Sequence[str]] = None,
    mixed: Optional[Dict[str, object]] = None,
) -> str:
    """The table a human reads, with the pass or fail of the five degree criterion in it.

    `mixed` is None for every run that builds each sample from one camera, and then this function
    writes exactly the file it has always written. It carries the bookkeeping of `--mixed-cameras`
    otherwise, see the block it feeds: how often each camera was drawn, how many estimates each row
    really rests on, and what a row means once the views of a sample no longer share a camera.
    """
    baseline = _baseline_index(baseline_csv, mixed is not None)
    lines = ["camera benchmark"]
    for key, value in header.items():
        lines.append(f"  {key} {value}")
    lines.append("")
    columns = (
        f"{'camera':<18}{'fov_true':>9}{'fov_pred':>10}{'fov_err':>9}{'pass':>6}"
        f"{'a_true':>8}{'a_pred':>8}{'a_err':>8}{'psnr':>8}{'ssim':>8}"
        f"{'RPA@5':>8}{'RPA@15':>8}{'RPA@30':>8}{'n':>4}"
    )
    lines.append(columns)
    lines.append("-" * len(columns))
    for row in rows:
        lines.append(
            f"{row['camera']:<18}{row['fov_true']:>9.2f}{row['fov_pred_mean']:>10.2f}"
            f"{row['fov_err']:>9.2f}{('ok' if row['fov_pass'] else 'FAIL'):>6}"
            f"{row['alpha_true']:>8.3f}{row['alpha_pred_mean']:>8.3f}{row['alpha_err']:>8.3f}"
            f"{row['psnr']:>8.2f}{row['ssim']:>8.4f}"
            f"{row['RPA@5']:>8.3f}{row['RPA@15']:>8.3f}{row['RPA@30']:>8.3f}{row['n_samples']:>4}"
        )

    lines.append("")
    # The weights of the head numbers. None for a plain run, where every row rests on the same
    # number of scenes and the means go through `_mean` exactly as they always did; the estimates
    # behind each row for a mixed one, where they do not, see `_weighted_mean`.
    def weights_of(selected: Sequence[Dict[str, object]]) -> Optional[List[float]]:
        return None if mixed is None else [float(int(row["n_samples"])) for row in selected]

    fov_errors = [float(row["fov_err"]) for row in rows]
    mean_err = _weighted_mean(fov_errors, weights_of(rows))
    failed = [str(row["camera"]) for row in rows if not row["fov_pass"]]
    lines.append(
        f"mean field of view error over {len(rows)} cameras {mean_err:.2f} deg, limit "
        f"{FOV_LIMIT_DEG:.1f} deg, {'PASS' if math.isfinite(mean_err) and mean_err <= FOV_LIMIT_DEG else 'FAIL'}"
    )
    lines.append(
        f"cameras above the limit {len(failed)} of {len(rows)}"
        + (f" ({', '.join(failed)})" if failed else "")
    )
    # A head number over an incomplete camera set is not the head number of a full run, and the
    # span of the field of view error across these cameras is tens of degrees, so a missing camera
    # moves it by more than the criterion it is compared against. Said loudly and next to the
    # number rather than only in the block at the bottom, because this is the line people quote.
    missing = list(mixed.get("uncovered", [])) if mixed is not None else []
    if missing:
        lines.append(
            f"WARNING: {len(missing)} of {len(rows) + len(missing)} test cameras got no estimate "
            f"at all ({', '.join(missing)}), so the numbers above are over {len(rows)} cameras and "
            "NOT comparable against a run that covered the whole set. Raise --samples"
        )
    wide = [row for row in rows if float(row["fov_true"]) > WIDE_LIMIT_DEG]
    lines.append(
        f"mean alpha error above {WIDE_LIMIT_DEG:.0f} deg "
        f"{_weighted_mean([float(row['alpha_err']) for row in wide], weights_of(wide)):.4f} "
        f"over {len(wide)} cameras"
    )
    lines.append(
        f"mean psnr {_weighted_mean([float(row['psnr']) for row in rows], weights_of(rows)):.3f}"
    )
    lines.append(
        f"mean ssim {_weighted_mean([float(row['ssim']) for row in rows], weights_of(rows)):.4f}"
    )

    # The two readings of the predicted field of view next to each other, because the gap between
    # them is a property of the reduction and a reader comparing two checkpoints has to be able to
    # see whether there is one at all, see `predicted_camera_per_view` and CSV_FIELDS. The spreads
    # are on the same lines on purpose: without a spread over the views the two columns are the
    # same number by construction, and a difference without one would be an arithmetic error.
    per_view = [row for row in rows if "fov_err_per_view" in row]
    if per_view:
        lines.append("")
        lines.append(
            "the two readings of the predicted field of view. fov_err averages the parameters over "
            "the views and converts once, fov_err_per_view converts every view and averages after. "
            "They are one number while the views share a camera, see predicted_camera_per_view"
        )
        lines.append(
            f"{'camera':<18}{'fov_err':>9}{'fov_err_per_view':>18}{'d':>9}"
            f"{'fov_view_spread':>17}{'alpha_view_spread':>19}"
        )
        for row in per_view:
            lines.append(
                f"{row['camera']:<18}{float(row['fov_err']):>9.2f}"
                f"{float(row['fov_err_per_view']):>18.2f}"
                f"{float(row['fov_err_per_view']) - float(row['fov_err']):>9.2f}"
                f"{float(row['fov_view_spread']):>17.2f}"
                f"{float(row['alpha_view_spread']):>19.4f}"
            )
        lines.append(
            f"mean field of view error per view over {len(per_view)} cameras "
            f"{_weighted_mean([float(row['fov_err_per_view']) for row in per_view], weights_of(per_view)):.2f} deg, "
            f"parameters averaged first "
            f"{_weighted_mean([float(row['fov_err']) for row in per_view], weights_of(per_view)):.2f} deg"
        )
        # The spread is the reason the two columns can differ at all, so the sentence that says a
        # zero spread means the two columns are one measurement belongs in the file, not only here.
        lines.append(
            f"spread over the views of a sample, mean "
            f"{_mean([float(row['fov_view_spread']) for row in per_view]):.2f} deg and "
            f"{_mean([float(row['alpha_view_spread']) for row in per_view]):.4f} alpha. This is the "
            "spread WITHIN a sample, not fov_pred_std and alpha_pred_std, which are the scatter over "
            "the samples. At zero the two readings above are the same measurement"
        )
        if mixed is not None:
            # Otherwise the two columns agreeing while the spread is large reads as a contradiction
            # of the sentence above it. With mixed cameras they agree for a different reason.
            lines.append(
                "with mixed cameras a record is ONE view, so the two columns are the same number "
                "for a second reason as well, both of them read off a single view. The spread next "
                "to them is still the spread of the SCENE that view came from, so it says how far "
                "the model pulled the views of that scene apart and is zero for a checkpoint that "
                "predicts one camera per scene, however far apart the true cameras were"
            )

    if mixed is not None:
        # What a row of the table above means once the views of a sample were drawn with different
        # cameras. Without this block the table is unreadable afterwards: `n` counts something else
        # than it does in a plain run, and the mixture itself is the only thing that says which
        # views a row rests on.
        lines.append("")
        lines.append(
            "mixed cameras. Every view of a sample was drawn with its own test camera, so a row is "
            "one camera and n counts SINGLE VIEW estimates of it, not scenes. Every error in the "
            "table is the error of one estimate against the camera that view really had, which is "
            "what the five degree criterion asks for; nothing is averaged over views"
        )
        lines.append(
            "the rows no longer see the same scenes, so two rows of one run are less comparable "
            "than in a plain run. Two runs of one checkpoint and two checkpoints still see the "
            "identical mixture, which is what the table is read for"
        )
        lines.append(
            "fov_pred_std and alpha_pred_std are the scatter over those estimates here and not "
            "over samples, and the means at the head of this file are weighted by n for the same "
            "reason, since the rows do not rest on the same number of estimates. psnr is the mean "
            "of the per view psnr, where a plain run takes -10 log10 of the mean mse, so the psnr "
            "of this file must not be differenced against the psnr of a plain one, and "
            "--baseline-csv refuses that pair"
        )
        counts = dict(mixed.get("counts", {}))  # type: ignore[arg-type]
        lines.append(f"{'camera':<18}{'views drawn':>13}{'estimates':>11}")
        for row in rows:
            name = str(row["camera"])
            lines.append(f"{name:<18}{counts.get(name, 0):>13}{int(row['n_samples']):>11}")
        # Drawn minus scored is the input and target split of the model, not a loss: a view that
        # was an input view was still drawn with its camera, the model still had to read it, and
        # only the rendered views can carry a psnr.
        lines.append(
            f"views drawn is every view of the mixture, estimates are the views the model rendered "
            f"and scored, {sum(int(row['n_samples']) for row in rows)} of "
            f"{sum(counts.values())} in all"
        )
        true_spread = mixed.get("true_spread", None)
        lines.append(
            "spread of the TRUE field of view over the views of a sample, mean "
            + ("none" if true_spread is None else f"{float(true_spread):.2f}")
            + " deg. This is the scale fov_view_spread above has to be read against, since that is "
            "the spread the model PREDICTED over the same views"
        )
        uncovered = list(mixed.get("uncovered", []))  # type: ignore[arg-type]
        if uncovered:
            lines.append(
                f"cameras no rendered view was drawn with, left out of the table rather than "
                f"reported as failed, {len(uncovered)} of {len(rows) + len(uncovered)} "
                f"({', '.join(uncovered)}). Raise --samples"
            )

    refined = [row for row in rows if "fov_err_refined" in row]
    if refined:
        # Written only by a --refine run, so an ordinary summary.txt is exactly what it always was.
        lines.append("")
        lines.append("after the refinement, gain positive means the camera got closer to the truth")
        lines.append(
            f"{'camera':<18}{'fov_err':>9}{'fov_err_refined':>17}{'gain':>9}{'with lines':>12}"
            f"{'at the limit':>14}{'psnr':>9}{'psnr_refined':>14}{'d_psnr':>9}"
            f"{'psnr_rebuilt':>14}{'d_rebuilt':>11}"
        )
        for row in refined:
            # A missing count is reported as unknown and never as full coverage: this block exists
            # to stop the refinement looking better supported than it was.
            counted = f"{_count(row, 'n_refine_lined')} of {int(row['n_samples'])}"
            limited = f"{_count(row, 'n_refine_limited')} of {int(row['n_samples'])}"
            # A run whose refinement was replaced from outside carries no refined image, so the
            # psnr columns say nan instead of inventing one.
            psnr_before = float(row["psnr"])
            psnr_after = float(row.get("psnr_refined", float("nan")))
            # The third pass, next to the second one and against the same `psnr`: a reader comparing
            # the two differences is reading the whole question off one line.
            psnr_rebuilt = float(row.get("psnr_rebuilt", float("nan")))
            lines.append(
                f"{row['camera']:<18}{float(row['fov_err']):>9.2f}"
                f"{float(row['fov_err_refined']):>17.2f}"
                f"{float(row['fov_err']) - float(row['fov_err_refined']):>9.2f}"
                f"{counted:>12}{limited:>14}"
                f"{psnr_before:>9.2f}{psnr_after:>14.2f}{psnr_after - psnr_before:>9.2f}"
                f"{psnr_rebuilt:>14.2f}{psnr_rebuilt - psnr_before:>11.2f}"
            )
        # The caveat belongs here and not only in the source, because this file is what gets read.
        # d_psnr is not the same kind of number as gain: the Gaussians and the poses are a
        # consistent explanation of the images UNDER the predicted camera, so moving the camera
        # alone costs psnr mechanically, however much closer to the truth the new camera is. A fall
        # is therefore evidence about the scene and the camera together, not a verdict on the
        # refinement; only a reconstruction rebuilt with the refined camera could give that.
        lines.append(
            "d_psnr is not a verdict on the refinement. The scene and the poses were built under "
            "the predicted camera and are frozen here, so changing the camera alone costs psnr "
            "even when the camera is right, see rescore_refined"
        )
        # d_rebuilt is the one that is a verdict, and the difference has to be stated where the two
        # columns stand next to each other, or they will be read as two versions of one number.
        lines.append(
            "d_rebuilt is the column that answers it. There the scene is BUILT with the refined "
            "camera, so a positive number says the better camera is a better reconstruction and not "
            "only a better estimate, see rebuild_with_refined"
        )
        mean_refined = _mean([float(row["fov_err_refined"]) for row in refined])
        lines.append(
            f"mean field of view error after the refinement over {len(refined)} cameras "
            f"{mean_refined:.2f} deg, before {_mean([float(row['fov_err']) for row in refined]):.2f} deg"
        )
        # The second half of the question, and the one the field of view error cannot answer: the
        # same target images, the same pixels, the same frozen scene, rendered with the refined
        # camera instead of the predicted one. A rise says the refinement improves the product, a
        # fall says the corrected camera no longer fits the scene that was built with the old one.
        lines.append(
            f"mean psnr after the refinement {_mean([row.get('psnr_refined') for row in refined]):.3f}, "
            f"before {_mean([float(row['psnr']) for row in refined]):.3f}"
        )
        lines.append(
            f"mean ssim after the refinement {_mean([row.get('ssim_refined') for row in refined]):.4f}, "
            f"before {_mean([float(row['ssim']) for row in refined]):.4f}"
        )
        # And the third pass, reported against the same `psnr` as the second one so the two
        # differences can be compared directly, see `rebuild_with_refined`.
        lines.append(
            f"mean psnr rebuilt with the refined camera "
            f"{_mean([row.get('psnr_rebuilt') for row in refined]):.3f}, "
            f"before {_mean([float(row['psnr']) for row in refined]):.3f}"
        )
        lines.append(
            f"mean ssim rebuilt with the refined camera "
            f"{_mean([row.get('ssim_rebuilt') for row in refined]):.4f}, "
            f"before {_mean([float(row['ssim']) for row in refined]):.4f}"
        )
        # The honest reading of the line above: a refinement with no lines did not run, and a row of
        # unchanged numbers means "never started" and not "tried and failed".
        total_samples = sum(int(row["n_samples"]) for row in refined)
        lines.append(
            f"samples the refinement had lines on {_total(refined, 'n_refine_lined')} "
            f"of {total_samples}, left at the prediction otherwise"
        )
        # And the other way a number can be a boundary rather than an answer: a focal length held
        # at the trust region did not converge there, it stopped there.
        lines.append(
            f"samples that ended at the focal length trust region "
            f"{_total(refined, 'n_refine_limited')} of {total_samples}"
        )
        # The psnr pair is a comparison only as long as both halves average over the same samples.
        lines.append(
            f"samples the psnr after the refinement rests on "
            f"{_total(refined, 'n_finite_psnr_refined')} of {total_samples}, "
            f"before the refinement {sum(int(row['n_finite_psnr']) for row in refined)}"
        )
        lines.append(
            f"samples the psnr rebuilt with the refined camera rests on "
            f"{_total(refined, 'n_finite_psnr_rebuilt')} of {total_samples}"
        )
        # The area diagnostic, see REFINE_FIELDS. A reader comparing the two psnr columns needs to
        # know whether the refined camera had more of the scored circle to fill, and the cameras
        # where that is so are the only ones worth listing; the rest draw all of it.
        drawn = [float(row.get("circle_drawn", float("nan"))) for row in refined]
        drawn_refined = [float(row.get("circle_drawn_refined", float("nan"))) for row in refined]
        lines.append(
            f"share of the scored image circle the render camera can draw, mean "
            f"{_mean(drawn):.4f} predicted and {_mean(drawn_refined):.4f} refined"
        )
        partial = [
            (row, before, after) for row, before, after in zip(refined, drawn, drawn_refined)
            if not (before >= 1.0 and after >= 1.0)
        ]
        if not partial:
            lines.append("every camera draws the whole circle, before and after")
        else:
            lines.append(
                "cameras that cannot draw all of it, so part of what they are scored on is "
                "background they cannot reach"
            )
            lines.append(f"{'camera':<18}{'drawn':>9}{'drawn_refined':>15}")
            for row, before, after in partial:
                lines.append(f"{row['camera']:<18}{before:>9.4f}{after:>15.4f}")

    unstable = unstable_rows(rows)
    if unstable:
        lines.append("")
        lines.append(
            f"WARNING: {len(unstable)} of {len(rows)} cameras produced samples the metrics could not "
            "use (NaN or infinite). Their means rest on the remaining samples only, so these numbers "
            "flatter an unstable checkpoint. n_finite_fov, n_finite_psnr, n_finite_psnr_refined and "
            "n_finite_psnr_rebuilt in the CSV say how many."
        )
        for row in unstable:
            # The refined count is named per row and not only in the run total above, because the
            # damage is per row: one camera whose second render failed on most samples is a gain
            # built out of the samples it dropped, and a total of the whole run hides it.
            after = (
                "" if "n_finite_psnr_refined" not in row
                else f", psnr after the refinement {int(row['n_finite_psnr_refined'])} "
                     f"of {int(row['n_samples'])}"
                     f", psnr rebuilt {int(row.get('n_finite_psnr_rebuilt', 0))} "
                     f"of {int(row['n_samples'])}"
            )
            lines.append(
                f"  {row['camera']:<18} fov {int(row['n_finite_fov'])} of {int(row['n_samples'])}, "
                f"psnr {int(row['n_finite_psnr'])} of {int(row['n_samples'])}{after}"
            )

    if baseline:
        lines.append("")
        lines.append("against the baseline, positive is better than the baseline")
        lines.append(f"{'camera':<18}{'d_psnr':>9}{'d_ssim':>9}{'d_RPA@5':>9}{'d_fov_err':>11}")
        for row in rows:
            other = baseline.get(str(row["camera"]))
            if other is None:
                continue
            lines.append(
                f"{row['camera']:<18}"
                f"{float(row['psnr']) - float(other['psnr']):>9.3f}"
                f"{float(row['ssim']) - float(other['ssim']):>9.4f}"
                f"{float(row['RPA@5']) - float(other['RPA@5']):>9.3f}"
                f"{float(other['fov_err']) - float(row['fov_err']):>11.3f}"
            )
    if samples:
        # Written out so a second checkpoint can be shown to have been given the same input. With
        # mixed cameras the entries carry the camera of every view as well, because that assignment
        # is the other half of the input and a row of the table cannot be read without it.
        lines.append("")
        lines.append(
            "frames, identical for every camera and every checkpoint at this seed"
            if mixed is None
            else "frames and the test camera of every view, identical for every checkpoint at this seed"
        )
        lines.extend(f"  {entry}" for entry in samples)
    return "\n".join(lines) + "\n"


def family_panel(pairs: List[Tuple[str, torch.Tensor, torch.Tensor]], path: str, gap: int = 4) -> None:
    """Ground truth next to the rendering for every camera of one family, one PNG, rows in order."""
    if not pairs:
        return
    rows = []
    for _, target, pred in pairs:
        left = target.detach().float().cpu().clamp(0, 1)
        right = pred.detach().float().cpu().clamp(0, 1)
        bar = torch.ones(3, left.shape[1], gap)
        rows.append(torch.cat([left, bar, right], dim=2))
    width = max(row.shape[2] for row in rows)
    padded = [
        row if row.shape[2] == width else torch.cat([row, torch.ones(3, row.shape[1], width - row.shape[2])], dim=2)
        for row in rows
    ]
    stacked = []
    for index, row in enumerate(padded):
        if index:
            stacked.append(torch.ones(3, gap, width))
        stacked.append(row)
    evaluate._save_tensor_image(torch.cat(stacked, dim=1), path)


# --- model and data ---------------------------------------------------------------------------------


def load_model(config, checkpoint: str, device: torch.device):
    """The checkpoint as an eval mode model, with the fly through render switched off.

    `evaluate.build_model` reads the path out of `config.evaluation`, and `ERayZer.forward` renders a
    thirty frame fly through for every batch as soon as that section exists. The benchmark calls the
    model a few hundred times and never looks at a video, so the section is removed again right after
    the weights are loaded.

    `build_model` also compares the config the checkpoint was trained with against the one it is
    being built from (`evaluate.check_checkpoint_config`) and refuses the pair when a switch like
    `model.camera_per_view` disagrees. That matters most here: the weights are identical either way,
    so a mismatch produces a complete table of wrong numbers and no warning anywhere.
    """
    if not os.path.isfile(checkpoint):
        raise FileNotFoundError(f"no checkpoint at {checkpoint}")
    config.evaluation = edict({"checkpoint_path": checkpoint, "out_dir": ""})
    model = evaluate.build_model(config, device, rank=0)
    config.pop("evaluation", None)
    config.inference = False
    model.eval()
    return model


def build_frame_source(config, data_path: str, camera: str, span: int):
    """The eval dataset of one environment, used for its frames and poses only.

    Built through `training.datasets.build_dataset` so the config keys map exactly as they do in
    training and evaluation. The benchmark then reads frames out of it itself, because it needs the
    native 1000 x 1000 fisheye frames for the remap, which the normal item path resizes away.
    """
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"no TartanAir data at {data_path}")
    if not isinstance(config.get("dataset", None), dict):
        config.dataset = edict()
    config.dataset.name = "tartanair"
    config.training.dataset = "tartanair"
    config.dataset.eval_path = data_path
    config.dataset.camera_name = camera
    config.dataset.camera_augmentation = False
    config.dataset.detect_lines = False
    config.data_repeat = 1
    # The benchmark picks its own frames (`select_samples`), so the selector only matters if someone
    # iterates the dataset the normal way; pinned here so that path would agree with this one.
    config.training.view_selector = dict(config.training.get("view_selector", {}))
    config.training.view_selector["use_curriculum"] = False
    config.training.view_selector["max_frame_dist"] = int(span)
    return build_config_dataset(config, split="eval")


def sample_batch(
    dataset, sample: Sample, device: torch.device
) -> Tuple[List[np.ndarray], torch.Tensor, torch.Tensor]:
    """The native frames, the poses and the index field of one sample.

    `_load_native_image`, `_load_poses` and `trajectories` are internals of `TartanAirDataset`. They
    are called rather than copied: the benchmark needs the unresized frames, which no public entry
    point hands out, and reimplementing the zip reading here would be a second copy to keep in step.
    """
    record = dataset.trajectories[sample.trajectory]
    frames = [dataset._load_native_image(record, index) for index in sample.frames]
    poses = dataset._load_poses(sample.trajectory)
    c2w = torch.from_numpy(np.stack([poses[index] for index in sample.frames])).float()
    image_index = torch.tensor(sample.frames, dtype=torch.long).unsqueeze(-1)
    index = torch.cat([image_index, torch.full_like(image_index, sample.trajectory)], dim=-1)
    return frames, c2w.to(device), index.to(device)


def front_batch(
    dataset, sample: Sample, device: torch.device
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Images, pixel intrinsics, poses and the index field of one real `lcam_front` sample."""
    record = dataset.trajectories[sample.trajectory]
    images, intrinsics = [], []
    for index in sample.frames:
        image, intr, _ = dataset._load_image_and_intrinsics(record, index)
        images.append(image)
        intrinsics.append(intr)
    stacked = torch.stack(images)
    size = int(stacked.shape[-1])
    # _load_image_and_intrinsics normalises by the image size when the config asks it to; the mask
    # wants pixels, so undo that here rather than guessing the convention later.
    intr_px = torch.stack(intrinsics)[0] * (size if dataset.normalize_intrinsics else 1.0)
    poses = dataset._load_poses(sample.trajectory)
    c2w = torch.from_numpy(np.stack([poses[index] for index in sample.frames])).float()
    image_index = torch.tensor(sample.frames, dtype=torch.long).unsqueeze(-1)
    idx = torch.cat([image_index, torch.full_like(image_index, sample.trajectory)], dim=-1)
    return stacked.to(device), intr_px, c2w.to(device), idx.to(device)


VIEW_SPLIT_SALT = 11_939
"""Third word of the seed, the one the target view split is drawn from, see `view_split_seed`."""


def view_split_seed(seed: int, sample_number: int) -> int:
    """The torch seed one SAMPLE is run at, so its target views are a function of `--seed` alone.

    `ERayZer._split_indices` draws the input views of a scene with `torch.randperm` whenever
    `training.random_split` is on, which the shipped config has, and it draws them from the global
    torch generator. Nothing in this benchmark seeded it, so the split was different in every run
    and different for every test camera inside a run. Three things followed and all three are
    wrong for a benchmark whose whole purpose is to compare one checkpoint against another:

    * two runs of ONE checkpoint scored different views, so psnr, ssim and the pose metrics moved
      between them,
    * two checkpoints were scored on different views, which is the comparison this file exists for,
    * with `--mixed-cameras` the split decides which CAMERA each estimate belongs to, so two runs
      of one checkpoint produced different rows and different field of view numbers.

    Per sample and not once per run, deliberately: the seed of a sample then does not depend on how
    much of the generator anything before it consumed, so every test camera of a sample is scored
    on the same views, the second forward pass of `rebuild_with_refined` draws the same split as
    the first by construction rather than by luck, and a run with `--cameras` set scores the views
    a full run scored.
    """
    return (int(seed) * 1_000_003 + VIEW_SPLIT_SALT * (int(sample_number) + 1)) % (2 ** 31 - 1)


def run_model(model, images, c2w, index, data_mask, device, amp_dtype, amp_enabled,
              fxfycxcy_override=None, seed=None):
    """One forward pass on a single sample, batch of one.

    The batch deliberately carries no `fxfycxcy`: the whole question is what the model reads off the
    images, so handing it the true intrinsics of the test camera would answer it for free. `c2w` is
    the ground truth the pose metric is scored against and the model does not read it either.
    `data_mask` is the validity region of the test camera, which the camera augmentation also passes
    during training and which is the same for every checkpoint, so it changes no comparison.

    `fxfycxcy_override` is passed straight to `ERayZer.forward` and is None for every pass but the
    rebuilt one (`rebuild_with_refined`). Both passes go through this one function so that they differ
    in the camera and in nothing else, down to the autocast context they run in.

    `seed` is the torch seed of the SAMPLE, see `view_split_seed`, and it is set here because this
    is the one line every forward pass of this benchmark goes through. Without it the target views
    are drawn from whatever state the global generator happened to be in.
    """
    if seed is not None:
        torch.manual_seed(int(seed))
    batch = {
        "image": images[None],
        "c2w": c2w[None],
        "index": index[None],
    }
    if data_mask is not None:
        batch["data_mask"] = data_mask.expand(images.shape[0], -1, -1, -1)[None].contiguous().to(device)
    ctx = (
        torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled)
        if device.type == "cuda"
        else nullcontext()
    )
    with torch.no_grad(), ctx:
        if fxfycxcy_override is None:
            # Called without the argument, so a plain run reaches the model exactly as it did
            # before the option existed, whatever the model's signature is.
            return model(batch)
        return model(batch, fxfycxcy_override=fxfycxcy_override)


def image_scores(
    pred: torch.Tensor, target: torch.Tensor, mask, views: Optional[Sequence[int]] = None
) -> Dict[str, float]:
    """mse, psnr, ssim and the scored fraction of one render [b, v, c, h, w] against its target.

    Both scorings of a refined run go through here, which is the point of it being a function: the
    refined render has to be measured by the identical expression on the identical pixels, or the
    difference between the two psnr columns would be partly the measurement rather than the camera.

    `views` selects which of the RENDERED views the mean runs over, and None, the default, is all of
    them, which is the number every run of this benchmark has reported. The mixed camera mode passes
    one view at a time, because there the views of a sample were drawn with different cameras and a
    psnr averaged over them would belong to no camera in the table. Everything else about the
    expression is the same either way, down to `evaluate.image_metrics` being called once on the
    whole render: a selection is a selection and not a second measurement.
    """
    if pred.shape != target.shape:
        raise RuntimeError(f"render {tuple(pred.shape)} and target {tuple(target.shape)} differ in shape")
    b, v, c, h, w = pred.shape
    if mask is not None and tuple(mask.shape[-2:]) != (h, w):
        raise RuntimeError(
            f"the scoring mask is {tuple(mask.shape[-2:])} but the render is {(h, w)}; the mask is "
            "built at the size of the input images, so the two have to agree"
        )
    masks = None if mask is None else mask.to(pred.device, pred.dtype).expand(b * v, -1, h, w)
    metrics = evaluate.image_metrics(pred, target, masks)

    def reduced(key: str) -> float:
        value = metrics[key]
        return float((value if views is None else value[:, list(views)]).mean().item())

    mse = reduced("mse")
    return {
        "mse": mse,
        "psnr": -10.0 * math.log10(max(mse, 1e-8)),
        "ssim": reduced("ssim"),
        "mask_fraction": reduced("mask_fraction"),
    }


def score_sample(
    result,
    mask,
    camera_model,
    gt_c2w,
    image_views: Optional[Sequence[int]] = None,
    camera_views: Optional[Sequence[int]] = None,
) -> Dict[str, float]:
    """PSNR, SSIM, RPA and the predicted camera of one forward pass, over the views selected.

    With both selectors None, which is every run that does not mix cameras, this is the record of
    the whole sample and every expression in it is the one that produced every number in the log:
    the image scores average over all rendered views and the camera is read off all views at once.

    The two selectors are two different numberings and must not be swapped. `image_views` indexes
    the TARGET views, the ones the render and the target images hold; `camera_views` indexes ALL
    views, the numbering `fxfycxcy` is in. The model draws its target views as a subset of the
    views (`target_idx`), so the camera of the j-th rendered view sits at row `target_idx[j]` of
    the intrinsics, and taking j for both would read off the wrong view's camera.

    One record per view is what `--mixed-cameras` scores, because there the views no longer share a
    camera: a record over all of them would compare one averaged prediction against several
    different true cameras, which is the reduction trap `predicted_camera_per_view` describes and
    the reason the five degree criterion is a criterion per single estimate.

    The two spreads always come from the WHOLE sample, whatever is selected. A single view has no
    spread, and the number worth reading next to a per view estimate is how far the views of the
    scene it came from disagreed, which is exactly what `train.view_spread` returns. The pose
    metrics are the whole sample too, and for a stronger reason: a pose metric compares a set of
    poses and one view has none, so a per view record carries the metric of its scene, see
    CSV_FIELDS.
    """
    pred = result.render.float().clamp(0, 1)
    target = result.get("target_image", None)
    if target is None:
        raise RuntimeError("the model returned no target_image, so there is nothing to score against")
    scores = image_scores(pred, target.float(), mask, image_views)
    intrinsics = result.fxfycxcy
    selected = (
        intrinsics if camera_views is None
        else intrinsics.reshape(-1, int(intrinsics.shape[-1]))[list(camera_views)]
    )
    fov_pred, alpha_pred = predicted_camera(selected, camera_model)
    views = gt_c2w.shape[0]
    rpa = evaluate_camera_pose_metrics(gt_c2w.detach(), result.c2w[0, :views].detach().float())
    # The second reading of the same intrinsics, see `predicted_camera_per_view`. Read here and
    # not in `summarise_camera`, because the views of a sample exist only at this point. The field
    # of view is read off the selected views and the spreads off all of them, see above; with
    # nothing selected the two are the same call and the three numbers are what they always were.
    whole = predicted_camera_per_view(intrinsics, camera_model)
    return {
        **scores,
        "fov_pred": fov_pred,
        "alpha_pred": alpha_pred,
        "fov_pred_per_view": (
            whole["fov_pred_per_view"] if camera_views is None
            else predicted_camera_per_view(selected, camera_model)["fov_pred_per_view"]
        ),
        "fov_view_spread": whole["fov_view_spread"],
        "alpha_view_spread": whole["alpha_view_spread"],
        **{key: float(value) for key, value in rpa.items()},
    }


def drawable_circle_share(
    fxfycxcy_px: torch.Tensor, h: int, w: int, camera_model: str, exact: bool
) -> float:
    """Share of the image circle a RENDERING camera can image at all, averaged over its views.

    One minus `evaluate.circle_mask_shortfall` of the camera model's own range, which is the
    function that already exists for this question and was not being used. The circle spanning the
    image width is the reference area the circle mask scores on, so a share below one says the
    camera is being scored on pixels it cannot reach, which it fills with background: a real cost
    of that camera, carried by the metric on purpose (see `rescore_refined`) and named here so that
    a reader can tell a psnr difference of fit from a psnr difference of area.

    A pinhole camera always draws the whole circle. An equidistant fisheye loses the rim once its
    focal length is short enough to push the border past the renderer's reach, and a (E)UCM camera
    loses it where its projection stops being defined, which is the case `circle_mask_shortfall`
    was written for and the case a wide refined camera can walk into.

    `exact` is the condition `loss_render_mask` computes: 3DGEER in its "projection" tile mode
    really fills the image out to the border, everything else stops at 90 degrees off axis. Getting
    it wrong here would report a shortfall the renderer does not have, or hide one it does.
    """
    drawn = render_mask(fxfycxcy_px.detach().float(), h, w, camera_model, exact=exact)
    missing = evaluate.circle_mask_shortfall(drawn, fxfycxcy_px.detach().float(), h, w)
    return float((1.0 - missing).mean().item())


def rescore_refined(
    result, renderer, outcome: RefineResult, mask, camera_model: str, exact: bool = False
) -> Dict[str, float]:
    """PSNR and SSIM of the target views rendered a second time, with the refined camera.

    The scene is the one the forward pass built and it is frozen; the poses are the ones the forward
    pass predicted; the only thing that changes is the camera, scaled by the refinement's focal
    length factor (`refined_intrinsics`). The renderer is the model's own `Renderer` instance, not a
    second one configured to look like it, so the two renders differ in the camera and in nothing
    else, and `--refine-steps 0` returns the first image bit for bit.

    The mask is the caller's scoring mask, UNCHANGED, and that is the decision this whole column
    rests on:

    * It is the mask of the TEST camera, built by `scoring_mask` from the remap validity and the
      true intrinsics of the camera the target images were resampled into. It does not contain the
      predicted camera at all, refined or not, which is what makes psnr comparable between two
      models in the first place (see the module docstring), and `psnr` against `psnr_refined` is
      exactly such a comparison between two cameras over one scene.
    * The target images did not move. A mask is a statement about which target pixels count, and
      nothing about the refinement changes which pixels of the ground truth exist.
    * A mask that followed the rendering camera would let the refinement win the comparison by
      scoring fewer or easier pixels, which is the local minimum `training/camera_refine.py` freezes
      its own pixel set against. A wider refined camera draws the scene into a smaller part of the
      frame and fills the rim with background; those pixels are a real cost of that camera and the
      measurement has to carry it, not mask it away.

    So the two numbers differ in the image and in nothing else. What they do NOT measure is the
    refinement of the whole reconstruction: the Gaussians stay as the predicted camera built them.
    That is also why a fall in psnr is not a verdict on the refinement, and the summary says so.

    `camera_model` and `exact` are only for the diagnostic pair `drawable_circle_share` returns.
    They change nothing about the rendering or the scoring, which is the point: the question of how
    much of the scored circle each camera can draw is answered next to the metric and not inside it.
    """
    target = result.get("target_image", None)
    if target is None:
        raise RuntimeError("the model returned no target_image, so there is nothing to score against")
    if int(target.shape[0]) != 1 or len(result.gaussians) != 1:
        raise RuntimeError("the benchmark runs one sample at a time, so the batch has to be one")
    cloud = result.gaussians[0]
    height, width = int(target.shape[-2]), int(target.shape[-1])
    predicted_px = result.fxfycxcy_target[:1].detach().float()
    refined_px = refined_intrinsics(result.fxfycxcy_target[:1], outcome)
    # .float() on everything the renderer is handed, which is what the autocast wrapper on
    # `Renderer.forward` does to the model's own call; doing it here as well means the second render
    # starts from the same floats as the first whether or not the forward pass ran under autocast.
    with torch.no_grad():
        render = renderer(
            cloud._xyz[None].float(),
            cloud.get_features[None].float(),
            cloud._scaling[None].float(),
            cloud._rotation[None].float(),
            cloud._opacity[None].float(),
            height,
            width,
            C2W=result.c2w_target[:1].detach().float(),
            fxfycxcy=refined_px,
        ).render
    scores = image_scores(render.float().clamp(0, 1), target.float(), mask)
    return {
        "psnr_refined": scores["psnr"],
        "ssim_refined": scores["ssim"],
        # Both shares from one function on one pair of cameras, so the two columns can only differ
        # by the camera, see `drawable_circle_share`.
        "circle_drawn": drawable_circle_share(predicted_px[0], height, width, camera_model, exact),
        "circle_drawn_refined": drawable_circle_share(
            refined_px[0], height, width, camera_model, exact
        ),
    }


def rebuild_with_refined(
    model, result, outcome: RefineResult, mask, images, gt_c2w, index, data_mask,
    device, amp_dtype, amp_enabled, seed=None,
) -> Dict[str, float]:
    """PSNR and SSIM of a reconstruction BUILT with the refined camera, not just rendered with it.

    `rescore_refined` moves the camera of a frozen scene and loses one to two decibel on every test
    camera, however much better the camera got, because the Gaussians are pixel aligned under the
    camera that built them and the scene is glued to it. That cost says nothing about the refined
    camera, which is why this third pass exists: the same images go through the model a second time
    with the refined intrinsics substituted for the predicted ones (`ERayZer.forward`,
    `replace_intrinsics`), so the rays, the Gaussians and the render all come from that camera. If
    the refinement is a real improvement and not only a better number, `psnr_rebuilt` is the column
    that shows it.

    Everything but the camera is held fixed. The same sample, the same images, the same autocast,
    the same scoring mask of the TEST camera and the same target images, for the reason
    `rescore_refined` spells out at length: a mask that followed the rendering camera would let a
    wider camera win by scoring fewer pixels. The predicted POSES are not carried over, they are
    predicted again, and they come out of the same deterministic pass over the same images, which
    the target image check below pins. `seed` is the sample's own torch seed and is what makes the
    view split of this pass the view split of the first one (`view_split_seed`); the check below
    then holds by construction rather than by whatever state the generator was left in.

    What this does NOT do is refine again on the rebuilt scene. One pass of refinement is what the
    refined columns report, and the rebuilt column has to be the product of exactly that one pass or
    the two would no longer be comparable.
    """
    target = result.get("target_image", None)
    if target is None:
        raise RuntimeError("the model returned no target_image, so there is nothing to score against")
    # The refined camera in the normalised form the model predicts and `forward` substitutes into,
    # built by the function that also builds the camera the refined field of view is read from, so
    # the rebuilt scene and the refined columns cannot drift apart.
    override = refined_intrinsics(result.fxfycxcy, outcome)
    rebuilt = run_model(model, images, gt_c2w, index, data_mask, device, amp_dtype, amp_enabled,
                        fxfycxcy_override=override, seed=seed)
    rebuilt_target = rebuilt.get("target_image", None)
    if rebuilt_target is None or not torch.equal(rebuilt_target, target):
        # The two passes have to draw the same view split, or `psnr` and `psnr_rebuilt` would be
        # scored against different ground truth and their difference would be the split rather than
        # the camera. The split is deterministic for an eval model, so this is a guard and not a
        # branch, and it is an error rather than a warning because the column would be meaningless.
        raise RuntimeError(
            "the rebuilt forward pass returned different target views than the first one, so the "
            "two scorings would not be comparable; the view split has to be deterministic"
        )
    scores = image_scores(rebuilt.render.float().clamp(0, 1), rebuilt_target.float(), mask)
    return {"psnr_rebuilt": scores["psnr"], "ssim_rebuilt": scores["ssim"]}


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", "-c", required=True, help="the config of the run the checkpoint comes from")
    parser.add_argument("--checkpoint", required=True, help="the checkpoint to score")
    parser.add_argument("--data", required=True, help="an image_<camera>.zip, a directory or a manifest txt")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--camera-set", choices=("remap", "front"), default="remap")
    parser.add_argument("--samples", type=int, default=10, help="scenes per test camera")
    parser.add_argument("--seed", type=int, default=20261128, help="frame selection seed, fixed on purpose")
    parser.add_argument("--span", type=int, default=45, help="frames between the first and the last view")
    parser.add_argument("--supersample", type=int, default=DEFAULT_SUPERSAMPLE)
    parser.add_argument("--mask", choices=MASK_MODES, default="circle")
    parser.add_argument("--front-fov", type=float, default=FRONT_FOV_DEG)
    parser.add_argument("--front-camera", default="lcam_front")
    parser.add_argument("--source-camera", default="lcam_fish", help="the camera the remap reads from")
    parser.add_argument("--cameras", default="", help="comma separated row names, empty means all")
    parser.add_argument("--no-data-mask", action="store_true", help="hide the test camera validity from the model")
    parser.add_argument("--mixed-cameras", action="store_true",
                        help="give every VIEW of a sample its own test camera instead of building "
                             "the whole sample from one, and score one record per rendered view "
                             "against the camera that view was drawn with; the assignment is "
                             "pinned by --seed and written into summary.txt; off by default, and "
                             "with it off this script writes exactly the bytes it wrote without "
                             "the option")
    parser.add_argument("--baseline-csv", default="", help="a cameras.csv to report the difference against")
    parser.add_argument("--refine", action="store_true",
                        help="refine the camera of every sample before scoring it, report the "
                             "field of view before and after, render the target views again "
                             "with the refined camera to report psnr and ssim before and after, "
                             "and build the scene a third time with that camera to report psnr and "
                             "ssim of the rebuilt reconstruction; costs a second forward pass per "
                             "sample; off by default, and with it off this script writes exactly "
                             "the bytes it wrote without the option")
    parser.add_argument("--refine-steps", type=int, default=DEFAULT_STEPS,
                        help="Adam steps of the refinement, 0 for the null operation")
    parser.add_argument("--refine-image-weight", type=float, default=REFINE_IMAGE_WEIGHT,
                        help="weight of the photometric term, see REFINE_IMAGE_WEIGHT")
    parser.add_argument("--refine-log-f-limit", type=float, default=DEFAULT_LOG_F_LIMIT,
                        help="trust region on the focal length in log units, 0 to switch it off; "
                             "the summary counts the samples that ended up pinned at it, because a "
                             "camera held at the boundary has not converged and must not be read "
                             "as one that did")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--set", "-s", action="append", nargs=2, default=[], metavar=("KEY", "VALUE"))
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    if not os.path.isfile(args.config):
        raise FileNotFoundError(f"no config at {args.config}")
    config = evaluate.load_config(args.config, args.set)
    config.inference = False

    camera_model = str(config.model.get("camera_model", "pinhole"))
    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    )

    remap = args.camera_set == "remap"
    if args.mixed_cameras and not remap:
        raise ValueError(
            "--mixed-cameras gives every view its own test camera, and the test cameras are made "
            "by resampling the fisheye source frames, so it needs --camera-set remap. The front "
            "set is the one real camera the frames were taken with and cannot be mixed"
        )
    if args.mixed_cameras and args.refine:
        raise ValueError(
            "--refine moves ONE focal length for the whole scene (see refine_camera), which is "
            "what a scene with one camera has. With --mixed-cameras the views really do have "
            "different focal lengths, so a single factor would describe none of them and the "
            "refined columns would be a number without a meaning. Run the two separately"
        )
    source_camera = args.source_camera if remap else args.front_camera
    if remap and "fish" not in source_camera:
        raise ValueError(
            f"--camera-set remap resamples the 195 degree lcam_fish frames, so --source-camera has "
            f"to be a fisheye camera, got {source_camera!r}"
        )
    cameras = test_cameras() if remap else [AugCamera("pinhole", float(args.front_fov), None)]
    names = [camera_name(c) for c in cameras] if remap else ["front_" + args.front_camera]
    if args.cameras:
        wanted = {part.strip() for part in args.cameras.split(",") if part.strip()}
        unknown = wanted - set(names)
        if unknown:
            raise ValueError(f"unknown camera names {sorted(unknown)}, available {names}")
        keep = [i for i, name in enumerate(names) if name in wanted]
        cameras = [cameras[i] for i in keep]
        names = [names[i] for i in keep]
    if args.mixed_cameras and len(cameras) < 2:
        raise ValueError(
            f"--mixed-cameras draws a camera per view out of the test camera list, and this run "
            f"has {len(cameras)} of them, so every view would get the same one. Widen --cameras"
        )

    dataset = build_frame_source(config, args.data, source_camera, args.span)
    num_views = int(config.training.num_views)
    lengths = [len(record.frame_entries) for record in dataset.trajectories]
    samples = select_samples(lengths, args.samples, num_views, args.span, args.seed)
    model = load_model(config, args.checkpoint, device)

    amp_dtype = torch.bfloat16 if str(config.training.get("amp_dtype", "bf16")).lower() == "bf16" else torch.float16
    amp_enabled = bool(config.training.get("use_amp", True)) and device.type == "cuda"
    size = int(config.model.image_tokenizer.image_size)

    out_dir = os.path.abspath(os.path.expanduser(args.out_dir))
    os.makedirs(out_dir, exist_ok=True)

    # Which test camera every view of every sample is drawn with, or None for one camera per sample,
    # which is what every run of this benchmark has done and what it still does by default. Drawn
    # here, once, from the seed alone, so it is in hand before the first forward pass and can be
    # written into the report whatever happens later, see `mixed_assignment`.
    mixture = (
        mixed_assignment(len(cameras), len(samples), num_views, args.seed)
        if args.mixed_cameras else None
    )

    records: Dict[str, List[Dict[str, float]]] = {name: [] for name in names}
    panels: Dict[str, List[Tuple[str, torch.Tensor, torch.Tensor]]] = {}
    panel_names: set = set()
    refine_seconds: List[float] = []
    rescore_seconds: List[float] = []
    rebuild_seconds: List[float] = []
    renderer = None
    # Which renderer draws the views and how it assigns tiles. Both decide whether anything is
    # drawn beyond 90 degrees off axis at all, so they decide what psnr means on the wide cameras;
    # `drawable_circle_share` needs the same condition `loss_render_mask` computes from them.
    renderer_name = str(config.model.get("renderer", "gsplat"))
    tile_mode = str(config.model.get("geer_tile_mode", "pbf"))
    beyond_90 = renderer_name == "geer" and tile_mode == "projection"
    if args.refine:
        # The model's own renderer, taken once and handed to every rescoring: the second render has
        # to come out of the same object with the same configuration as the first, see
        # `rescore_refined`.
        renderer = getattr(model, "renderer", None)
        if renderer is None:
            raise RuntimeError(
                "--refine scores the target views again with the refined camera and needs the "
                "model's own renderer for it, but this model has no .renderer attribute"
            )
    if args.refine and remap:
        # The sharpest detection there is, which is what DEFAULT_LINE_NATIVE_SIZE names as the right
        # setting for a per scene refinement: it runs on a handful of frames and can afford it,
        # unlike a training step. The memo below is what keeps that affordable across 15 cameras.
        dataset.line_native_size = 0
        # A cache built during training holds lines at the training resolution, and reading them
        # would undo the line above without changing a word of the report. Detecting again costs a
        # few seconds per sample, which a benchmark can pay and a training step cannot.
        dataset.line_cache_dir = None
        dataset._source_lines = SourceLineCache(dataset._source_lines)

    for sample_number, sample in enumerate(samples):
        if remap:
            frames, gt_c2w, index = sample_batch(dataset, sample, device)
        else:
            images_front, intr_px_front, gt_c2w, index = front_batch(dataset, sample, device)
        for view_cameras, view_rows in sample_passes(
            cameras, names, mixture, sample_number, num_views
        ):
            if remap:
                images, valid, intr_px = remap_sample(frames, view_cameras, size, args.supersample)
                images = images.to(device)
            else:
                images, valid, intr_px = images_front, None, intr_px_front
            # From the images, not from the config: ERayZer renders at the resolution it is fed, and
            # the resize of the real pinhole frames is what finally decides that resolution.
            height = width = int(images.shape[-1])
            # One mask row per view, gathered onto the views the model really renders once they are
            # known. With one camera for the sample every row is the same mask and the gather
            # changes no number, see `target_views_mask`.
            view_masks = scoring_mask(valid, intr_px, height, width, args.mask)
            result = run_model(
                model,
                images,
                gt_c2w,
                index,
                None if (args.no_data_mask or valid is None) else valid,
                device,
                amp_dtype,
                amp_enabled,
                seed=view_split_seed(args.seed, sample_number),
            )
            mask = target_views_mask(view_masks, result.target_idx)
            # What this pass contributes, and it is the one place the two modes part. One camera for
            # the whole sample is ONE record over all its rendered views, the record every run of
            # this benchmark has written. Mixed cameras are one record PER rendered view, each read
            # off the camera that view was drawn with and filed under that camera's row, because
            # the views of the pass no longer share a truth that a mean could be compared against.
            if mixture is None:
                scored = [(view_rows[0], view_cameras[0], 0, None, None)]
            else:
                scored = [
                    (view_rows[int(view)], view_cameras[int(view)], image_view,
                     (image_view,), (int(view),))
                    for image_view, view in enumerate(result.target_idx[0].tolist())
                ]
            for name, camera, image_view, image_views, camera_views in scored:
                records[name].append(
                    score_sample(result, mask, camera_model, gt_c2w, image_views, camera_views)
                )
                # The first time a row is scored, rather than the first sample: a mixed run covers
                # only some of the cameras in its first sample and still gets a panel row for each
                # of them. With one camera per sample that first time IS sample zero, camera by
                # camera and in order, so the panels of a plain run are the ones it always drew.
                if name not in panel_names:
                    panel_names.add(name)
                    panels.setdefault(camera.model, []).append(
                        (name, result.target_image[0, image_view].float(),
                         result.render[0, image_view].float())
                    )
                extra = ""
                if args.refine:
                    started = time.perf_counter()
                    fov_refined, outcome = refine_prediction(
                        result,
                        camera_model,
                        config,
                        steps=args.refine_steps,
                        image_weight=args.refine_image_weight,
                        log_f_limit=args.refine_log_f_limit,
                        line_pixels=(
                            source_lines(dataset, sample, frames, view_cameras, images, valid,
                                         result.input_idx[0])
                            if remap else None
                        ),
                        name=f"{name} #{sample_number}",
                    )
                    records[name][-1]["fov_refined"] = fov_refined
                    # Counted, not only printed: a sample with no lines was not refined at all, and
                    # a table of unchanged cameras would otherwise read as "refinement does not
                    # help". The trust region is the same kind of trap from the other side, a
                    # camera stopped at the boundary rather than one that converged there, so it is
                    # carried too.
                    records[name][-1]["refine_lines"] = outcome.num_lines
                    records[name][-1]["refine_hit_limit"] = int(outcome.hit_focal_limit)
                    refine_seconds.append(time.perf_counter() - started)
                    # And the second half: the same target views, the same mask, the refined camera.
                    started = time.perf_counter()
                    records[name][-1].update(
                        rescore_refined(result, renderer, outcome, mask, camera_model, beyond_90)
                    )
                    rescore_seconds.append(time.perf_counter() - started)
                    # And the third: the same images through the model again, with the refined
                    # camera built into the scene instead of applied to a finished one.
                    started = time.perf_counter()
                    records[name][-1].update(
                        rebuild_with_refined(
                            model, result, outcome, mask, images, gt_c2w, index,
                            None if (args.no_data_mask or valid is None) else valid,
                            device, amp_dtype, amp_enabled,
                            seed=view_split_seed(args.seed, sample_number),
                        )
                    )
                    rebuild_seconds.append(time.perf_counter() - started)
                    extra = (
                        f" refined {fov_refined:7.2f} ({outcome.num_lines} lines, "
                        f"{refine_seconds[-1]:.1f} s"
                        + (", at the focal length limit)" if outcome.hit_focal_limit else ")")
                        + f" psnr {records[name][-1]['psnr_refined']:6.2f}"
                        + f" rebuilt {records[name][-1]['psnr_rebuilt']:6.2f}"
                    )
                print(
                    f"[{sample_number + 1}/{len(samples)}] {name:<18} "
                    f"fov {records[name][-1]['fov_pred']:7.2f} true {camera.fov_deg:7.2f} "
                    f"psnr {records[name][-1]['psnr']:6.2f}{extra}",
                    flush=True,
                )

    rows = [summarise_camera(camera, name, records[name]) for camera, name in zip(cameras, names)]
    uncovered: List[str] = []
    if mixture is not None:
        # A camera that never landed on a rendered view has no estimate at all, and a row of NaN
        # reading FAIL would say the checkpoint missed a camera it was never asked about. The names
        # are reported in the mixed block of the summary instead. A plain run cannot reach this,
        # where every camera is scored on every sample.
        uncovered = [str(row["camera"]) for row in rows if int(row["n_samples"]) == 0]
        rows = [row for row in rows if int(row["n_samples"]) > 0]
        # The mode, written into the data file and not only into the report, see MIXED_FIELDS: a
        # row of this run must never be differenced against a row of a plain one, and nothing else
        # in the file says which it is.
        for row in rows:
            row[MIXED_FIELDS[0]] = "per_view"
        if not rows:
            raise RuntimeError(
                "no test camera landed on a rendered view, so there is nothing to score. Raise "
                "--samples or widen --cameras"
            )
    write_csv(os.path.join(out_dir, "cameras.csv"), rows, csv_fields(rows))
    header = {
        "checkpoint": args.checkpoint,
        "config": args.config,
        "data": args.data,
        "camera_model": camera_model,
        "camera_set": args.camera_set,
        "samples": len(samples),
        "seed": args.seed,
        "mask": args.mask,
        "image_size": size,
        "source": f"{source_camera} at {FISH_FOV_DEG} deg" if remap else source_camera,
        # What drew the images, in every run and not only in a refined one, see RENDERER_FIELDS.
        # Appended after the lines that were here before them, so the difference to the summary
        # this script used to write is two inserted lines and nothing moved.
        "renderer": f"{renderer_name}, geer_tile_mode {tile_mode}",
        "beyond_90_deg": (
            "yes, the camera model's own range" if beyond_90 else "no, cut at 90 degrees off axis"
        ),
        # Which views were scored, in every run, see SPLIT_FIELDS. Named rather than assumed
        # because it is the one header line that reports a change to a number.
        "view_split": (
            f"target views drawn per sample from torch seeded with {args.seed}, identical for "
            f"every test camera, every checkpoint and every run"
        ),
    }
    added = RENDERER_FIELDS + SPLIT_FIELDS
    assert tuple(list(header)[-len(added):]) == added, (
        "RENDERER_FIELDS and SPLIT_FIELDS name the lines a plain summary.txt gained, and the test "
        "that pins the difference to exactly those lines reads them, so they have to stay in step"
    )
    if mixture is not None:
        # Added behind the assertion above and only when the mode ran, for the reason the refine
        # lines are: a plain summary.txt has to stay the file it was.
        header["mixed_cameras"] = (
            f"every view of a sample drawn with its own test camera, assignment pinned by seed "
            f"{args.seed} and salt {MIXED_SEED_SALT}, one record per rendered view"
        )
    if args.refine:
        # The detection resolution is read back from what the detections actually came in at,
        # rather than from the setting that was asked for, because it is the number that decides
        # whether the plumb lines carry any signal at all.
        sizes = sorted(getattr(dataset._source_lines, "sizes", set())) if remap else []
        lines_from = (
            f"the source frames at {', '.join(str(s) for s in sizes) or 'no'} px"
            if remap
            else "renders of the input views, so a result here is not a verdict on the refinement"
        )
        header["refine"] = (
            f"{args.refine_steps} steps, image weight {args.refine_image_weight}, "
            f"focal length limit {args.refine_log_f_limit}, lines from {lines_from}, "
            f"{float(np.mean(refine_seconds)) if refine_seconds else float('nan'):.1f} s per sample"
        )
        # The cost of the second half, reported on its own line rather than folded into the one
        # above: it is one more render of the target views and nothing else, and a reader comparing
        # a refined run against a plain one should be able to see how much of the time it was.
        header["rescore"] = (
            "the target views rendered again with the refined camera and scored on the same mask, "
            f"{float(np.mean(rescore_seconds)) if rescore_seconds else float('nan'):.2f} s per sample"
        )
        # The third pass is a whole forward pass and roughly doubles the model time of a sample, so
        # it gets its own line rather than hiding inside the one above.
        header["rebuild"] = (
            "the scene built again with the refined camera and scored on the same mask, "
            f"{float(np.mean(rebuild_seconds)) if rebuild_seconds else float('nan'):.2f} s per sample"
        )
    sample_lines = [
        f"{dataset.trajectories[sample.trajectory].name} frames {list(sample.frames)}"
        + ("" if mixture is None else f" cameras {[names[i] for i in mixture[number]]}")
        for number, sample in enumerate(samples)
    ]
    mixed_report = None
    if mixture is not None:
        drawn = [names[index] for chosen in mixture for index in chosen]
        # The spread of the TRUE field of view over the views of a sample, by the very function the
        # predicted spread is measured with (`train.view_spread`), so the two numbers in the report
        # are the same quantity and can be read against each other.
        spreads = _finite([
            view_spread(
                torch.tensor([float(cameras[index].fov_deg) for index in chosen]), 1
            )
            for chosen in mixture
        ])
        mixed_report = {
            "counts": {name: drawn.count(name) for name in names},
            "uncovered": uncovered,
            "true_spread": float(np.mean(spreads)) if spreads else None,
        }
    text = summary_text(rows, header, args.baseline_csv or None, sample_lines, mixed_report)
    with open(os.path.join(out_dir, "summary.txt"), "w", encoding="utf-8") as handle:
        handle.write(text)
    for family, pairs in panels.items():
        family_panel(pairs, os.path.join(out_dir, f"panel_{family}.png"))
    print(text)
    print(f"written to {out_dir}")


if __name__ == "__main__":
    main()
