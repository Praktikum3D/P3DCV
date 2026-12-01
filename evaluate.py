from __future__ import annotations

import argparse
import csv
import hashlib
import importlib
import os
import random
from contextlib import nullcontext
from typing import Any, Dict, Iterable, Optional, Tuple

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
import yaml
from easydict import EasyDict as edict
from PIL import Image
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler

import erayzer_core  # noqa: F401
from erayzer_core.model.utils_gaussian import loss_render_mask
from erayzer_core.utils.camera_eval import align_similarity, evaluate_camera_pose_metrics
from erayzer_core.utils.image_metrics import ssim
from train import adapt_gaussian_head
from training.camera_augmentation import MODEL_CODES
from training.datasets import build_dataset as build_config_dataset


def _to_edict(value: Any) -> Any:
    if isinstance(value, dict):
        return edict({k: _to_edict(v) for k, v in value.items()})
    if isinstance(value, list):
        return [_to_edict(v) for v in value]
    return value


def _parse_value(value: str) -> Any:
    lowered = value.lower()
    if lowered == "true":
        return True
    if lowered == "false":
        return False
    if lowered in {"none", "null"}:
        return None
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        return value


def _set_nested(config: Dict[str, Any], dotted_key: str, value: Any) -> None:
    cursor = config
    parts = dotted_key.split(".")
    for key in parts[:-1]:
        cursor = cursor.setdefault(key, {})
    cursor[parts[-1]] = value


def load_config(path: str, overrides: Iterable[Tuple[str, str]]) -> edict:
    with open(path, "r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    for key, value in overrides:
        _set_nested(data, key, _parse_value(value))
    return _to_edict(data)


def setup_distributed() -> Tuple[torch.device, int, int, int]:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size > 1:
        dist.init_process_group(backend="nccl")
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
    else:
        device = torch.device("cpu")
    return device, rank, local_rank, world_size


def cleanup_distributed() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def build_model(config: edict, device: torch.device, rank: int) -> torch.nn.Module:
    module_name, class_name = config.model.class_name.rsplit(".", 1)
    model_cls = importlib.import_module(module_name).__dict__[class_name]
    model = model_cls(config).to(device)
    ckpt_path = config.evaluation.checkpoint_path
    checkpoint = torch.load(ckpt_path, map_location=device)
    state_dict = checkpoint.get("model", checkpoint)
    state_dict = {
        key.removeprefix("module."): value
        for key, value in state_dict.items()
    }
    # Same rebuild the training entry point does: a checkpoint of a one Gaussian per pixel head is
    # widened onto a model with more of them, which is what makes the step 0 comparison between the
    # two possible at all. A checkpoint that already has the fine head passes through untouched.
    state_dict = adapt_gaussian_head(state_dict, model)
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if rank == 0:
        print(f"Loaded checkpoint: {ckpt_path}")
    if missing and rank == 0:
        print(f"Missing keys: {len(missing)}")
    if unexpected and rank == 0:
        print(f"Unexpected keys: {len(unexpected)}")
    return model


EVALUATION_SEED = 20261201
"""Default seed of an evaluation. Any fixed number; what matters is that there IS one.

Until this existed `evaluate.py` seeded nothing: not torch, not numpy, not Python's `random`, and
its DataLoader had neither a generator nor a worker_init_fn, while `train.py` had all of them. On
the stored frames that was invisible, because the eval loader picks its views by linspace and reads
the camera off the file. On the augmented path it was not: `_augmented_views` draws its camera from
`random.getrandbits(63)`, Python's global random, which is seeded from the operating system at
startup, so EVERY RUN SAW DIFFERENT CAMERAS. Three runs of one config drew 104, 123 and 87 degrees
for their first sample. Any two runs compared on that path were comparing their draws as much as
their subject, and a difference of about a dB was indistinguishable from noise.
"""


def seed_everything(seed: int) -> None:
    """Pin every generator the loader and the model draw from, in this process."""
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)


def worker_init_fn(worker_id: int) -> None:
    """Pin the generators inside a data loader worker, the same way train.py does.

    A worker is a separate process, so the seeding above does not reach it; torch gives it a seed
    derived from the loader's generator and this carries that on to numpy and to Python's random,
    which is the one the camera draw actually uses.
    """
    seed = (torch.initial_seed() + worker_id) % 2**32
    random.seed(seed)
    np.random.seed(seed)


def build_dataloader(config: edict, rank: int, world_size: int) -> DataLoader:
    training = config.training
    dataset = build_config_dataset(config, split="eval")
    sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=False) if world_size > 1 else None
    seed = int(config.get("evaluation", edict()).get("seed", EVALUATION_SEED))
    # An explicit generator rather than the global one: the seed a worker gets is drawn from it
    # when iteration starts, and the global generator has had the whole model construction drawn
    # out of it by then. Tying it here makes the draw independent of everything that happened in
    # between, so two runs that differ in a config flag still see the same data.
    generator = torch.Generator()
    generator.manual_seed(seed + rank)
    return DataLoader(
        dataset,
        batch_size=int(training.get("batch_size_per_gpu", 1)),
        shuffle=False,
        sampler=sampler,
        num_workers=int(training.get("num_workers", 2)),
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
        worker_init_fn=worker_init_fn,
        generator=generator,
    )


LOWRES_CAVEAT_COMMON = (
    "psnr_lowres renders at the fine resolution and averages the rendering down to the token "
    "resolution before scoring, against the real frame at that resolution. It is the column to "
    "compare with every number this project measured before the finer head existed. It is not quite "
    "the identical measurement: averaging a rendering also removes rendering noise and smooths "
    "edges, which is a real advantage of drawing at the fine resolution and not a measurement "
    "error, but it is not the sharpness the finer head is for. scripts/hires_antialias_split.py "
    "separates the two by scoring the SAME coarse model drawn at the fine resolution."
)

LOWRES_CAVEAT_RESAMPLED_TARGET = (
    " This run also resamples its target: with dataset.camera_augmentation the loader runs one "
    "remap at the fine size and box averages it down, so the coarse frame here is not bit for bit "
    "the one a coarse run reads, and the target carries a resampling difference the coarse model "
    "never had to pay. Without the augmentation the two resolutions are independent resamples on "
    "one geometry, the coarse frame IS the one a coarse run reads, and this paragraph does not "
    "apply."
)


DRAW_NOTE = (
    "This run drew its cameras, so data_fingerprint is what makes it comparable with another run: "
    "two runs may be subtracted only if their fingerprints match, which proves they saw the same "
    "scenes, the same frames and the same drawn cameras. Different fingerprints mean the "
    "difference between the numbers contains the difference between the draws, and on this path "
    "that is worth about a dB on its own. To measure how much the draw itself is worth, run the "
    "same arm twice with different evaluation.seed and compare; to compare two arms, keep it."
)
"""Why a drawn-camera run needs its fingerprint read before its number is used."""

ORACLE_NOTE = (
    "This run replaced part of what the network predicts with the truth from the batch, so its "
    "absolute numbers belong to NO table but its own. Read it only against a run of the same "
    "config on the same scenes with the oracle off; the difference is the answer and the levels "
    "are not. An oracle also only exists where the truth does, which is the camera augmentation: "
    "it draws every camera and every pose, so dataset.camera_augmentation must be on and the "
    "holdout numbers, which come from the stored frames, are a different measurement entirely. A "
    "pose oracle additionally costs a second forward pass, because the true poses have to be "
    "aligned into the frame and the scale the model works in before they mean anything."
)
"""Why an oracle run's levels may not be compared with anything else, written where it is read."""

INPUT_VIEW_NOTE = (
    "psnr_input scores the INPUT views, the ones the Gaussians are pixel aligned to, so it asks "
    "whether the model can reproduce what it was shown rather than predict what it was not. It is "
    "an easier question by construction and its value alone means little; the gap to psnr is the "
    "diagnosis. A small gap means both groups are equally blurry and the limit is the "
    "representation, its resolution or its capacity. A large gap means the detail is in the scene "
    "and the geometry does not carry it to a new viewpoint, which is a different problem with a "
    "different fix."
)
"""Why psnr_input is only meaningful next to psnr, written where the number is read."""


def lowres_caveat(config: edict) -> str:
    """How psnr_lowres differs from an old number, for THIS run's data path.

    Path dependent on purpose. The averaging applies always. The second effect, that the coarse
    frame is a resampling of the fine one rather than the frame a coarse run reads, is a property
    of the camera augmentation alone: on the plain path the loader resamples each resolution from
    the source on one geometry, the coarse frame is bit for bit what a coarse run gets, and the
    model hands both runs the same expression for the target, which
    tests/test_hires_head.py pins with torch.equal. Printing it there anyway would make a real
    result look smaller than it is, and a caveat that claims too much is as bad as one that says
    too little.

    Written into metrics.txt and printed, not just recorded in a commit message: the number
    outlives the conversation it was asked for in, and whoever reads it next has to see this.
    """
    caveat = LOWRES_CAVEAT_COMMON
    dataset = config.get("dataset", edict())
    if bool(dataset.get("camera_augmentation", False)):
        caveat += LOWRES_CAVEAT_RESAMPLED_TARGET
    return caveat


def score_views(
    pred: torch.Tensor, target: torch.Tensor, mask: Optional[torch.Tensor]
) -> torch.Tensor:
    """mse per rendered view, [b, v], over the masked pixels only.

    One function for both resolutions, so the two columns of a run differ in the pixels they are
    taken on and in nothing about the expression itself.
    """
    channels = pred.shape[2]
    if mask is None:
        return (pred - target).pow(2).flatten(2).mean(dim=2)
    return ((pred - target).pow(2) * mask).flatten(2).sum(2) / (
        mask.flatten(2).sum(2) * channels
    ).clamp_min(1.0)


def pad_views_like_model(values: torch.Tensor, v_all: int) -> torch.Tensor:
    """Repeat the last view up to `v_all`, which is what ERayZer.forward does to the images.

    An override replaces the predicted quantity for EVERY view, padding views included, so the
    truth has to be padded the same way or the shapes will not match. With the ten views the real
    config uses nothing is padded and this returns its input.
    """
    if values.shape[1] >= v_all:
        return values[:, :v_all]
    extra = v_all - values.shape[1]
    tail = values[:, -1:].repeat(1, extra, *([1] * (values.ndim - 2)))
    return torch.cat([values, tail], dim=1)


def true_intrinsics(batch: Dict[str, torch.Tensor], predicted: torch.Tensor) -> torch.Tensor:
    """The camera the augmentation drew, in the layout and the columns the model predicts.

    `batch["fxfycxcy"]` is already normalised by the image size and already per view. The camera
    models with extra shape parameters need them appended: alpha from `aug_alpha_true`, which the
    loader reports per sample or per view, and beta, which is 1 for every camera the augmentation
    can draw, since it draws UCM and not EUCM cameras.

    THE EQUIDISTANT CASE HAS NO TRUE ALPHA, and it is the one that can quietly ruin this. A quarter
    of the draws are equidistant fisheyes, and a UCM cannot be one: `true_alpha` reports the alpha
    of the closest UCM by SHAPE, fitted on radii normalised to the image edge, while
    `batch["fxfycxcy"]` reports the focal length of the EQUIDISTANT camera. The two describe
    different cameras, by 0.6 percent of the focal length at 150 degrees and 2 percent at 195, and
    putting them in one row would force a camera that exists nowhere, which is worse for the model
    than either of them alone. So for those draws the focal length is recomputed from the fitted
    alpha, `f = (size / 2) / rho(fov / 2, alpha)`, which makes the row one coherent camera: the best
    camera of the family the MODEL can express, which is what an upper bound for this model means.
    The residual of that fit is the price, and it is named in the note rather than hidden.

    Only correct where the augmentation drew the camera. On the stored frames `batch["fxfycxcy"]`
    carries the nominal fx = width / 2 of the pinhole convention, which for the 195 degree
    equidistant lcam_fish is not the camera at all, so an oracle there would force a WRONG camera
    and print it as an upper bound; `oracle_overrides` refuses that case rather than computing it.
    """
    b, v_all = predicted.shape[0], predicted.shape[1]
    truth = pad_views_like_model(batch["fxfycxcy"].to(predicted), v_all).clone()
    columns = predicted.shape[-1]
    if columns == 4:
        return truth

    alpha = batch["aug_alpha_true"].to(predicted)
    alpha = alpha.reshape(b, -1, 1) if alpha.ndim > 1 else alpha.reshape(b, 1, 1)
    alpha = pad_views_like_model(alpha.expand(b, alpha.shape[1], 1), v_all)
    if alpha.shape[1] != v_all:  # one camera for the sample, repeated over its views
        alpha = alpha[:, :1].expand(b, v_all, 1)

    if "aug_model" in batch and "aug_fov_true" in batch:
        fisheye = (batch["aug_model"] == MODEL_CODES["fisheye"]).to(predicted)
        fisheye = fisheye.reshape(b, -1, 1)
        fisheye = (
            pad_views_like_model(fisheye, v_all)
            if fisheye.shape[1] == v_all
            else fisheye[:, :1].expand(b, v_all, 1)
        )
        fov = batch["aug_fov_true"].to(predicted).reshape(b, -1, 1)
        fov = pad_views_like_model(fov, v_all) if fov.shape[1] == v_all else fov[:, :1].expand(b, v_all, 1)
        half = torch.deg2rad(fov) / 2.0
        # rho of the UCM at the edge of the image, with the fitted alpha
        rho = torch.sin(half) / (alpha + (1.0 - alpha) * torch.cos(half)).clamp_min(1e-6)
        consistent = 0.5 / rho.clamp_min(1e-6)
        truth[..., 0:1] = torch.where(fisheye > 0.5, consistent, truth[..., 0:1])
        truth[..., 1:2] = torch.where(fisheye > 0.5, consistent, truth[..., 1:2])

    truth = torch.cat([truth, alpha], dim=-1)
    if columns == 6:  # EUCM beta, and every camera the augmentation draws is a UCM, so exactly 1
        truth = torch.cat([truth, torch.ones_like(truth[..., :1])], dim=-1)
    return truth


def oracle_overrides(config: edict, batch, result, model, device):
    """What to hand `ERayZer.forward` for this run's oracles, and the scale the poses were aligned by.

    Returns (fxfycxcy_override, c2w_override, scale) with None where an oracle is off. The pose
    alignment needs the model's own poses, so a pose oracle costs the forward pass that `result`
    came from; that is why this takes a result rather than producing one.
    """
    evaluation = config.get("evaluation", edict())
    want_camera = bool(evaluation.get("oracle_camera", False))
    want_pose = bool(evaluation.get("oracle_pose", False))
    if not (want_camera or want_pose):
        return None, None, None, None
    if not bool(config.get("dataset", edict()).get("camera_augmentation", False)):
        raise ValueError(
            "an oracle needs the truth, and only dataset.camera_augmentation has it: it draws "
            "every camera and every pose. On the stored frames batch['fxfycxcy'] is the nominal "
            "fx = width / 2 of the pinhole convention, which is not the camera of a 195 degree "
            "equidistant lcam_fish, so an oracle there would force a wrong camera and print it as "
            "an upper bound. Run the oracle on the augmented path and compare it only with itself."
        )

    predicted_k = result.fxfycxcy.reshape(result.c2w.shape[0], result.c2w.shape[1], -1)
    camera = true_intrinsics(batch, predicted_k) if want_camera else None
    moved = None
    if camera is not None:
        # How far the oracle actually moved the camera. Without this a drop in psnr is unreadable:
        # a camera that barely moved and a reconstruction that got much worse would point at a bug
        # here, while a camera that moved a long way explains itself, because the depth head was
        # calibrated against the camera the network predicted and nothing told it the rays changed.
        predicted_f = predicted_k[..., 0].float()
        moved = {
            "fx_rel": float(
                ((camera[..., 0].float() - predicted_f).abs() / predicted_f.abs().clamp_min(1e-6)).mean()
            )
        }
        if predicted_k.shape[-1] >= 5:
            moved["alpha_abs"] = float((camera[..., 4].float() - predicted_k[..., 4].float()).abs().mean())

    pose, scale = None, None
    if want_pose:
        v_all = result.c2w.shape[1]
        truth = pad_views_like_model(batch["c2w"].to(result.c2w), v_all)
        aligned = []
        scales = []
        for sample in range(truth.shape[0]):
            # Into the frame and the scale this model works in. Without it the true poses are in a
            # unit the predicted depths know nothing about and the reconstruction collapses.
            fitted, factor = align_similarity(truth[sample].float(), result.c2w[sample].float())
            aligned.append(fitted)
            scales.append(float(factor))
        pose = torch.stack(aligned).to(result.c2w)
        scale = sum(scales) / len(scales)
    return camera, pose, scale, moved


def autocast_context(config: edict, device: torch.device):
    """The precision the forward pass of an evaluation runs in.

    One function, so every tool that reports a number about a model runs its forward pass in the
    same arithmetic. A second hand rolled autocast somewhere else would be a difference nobody
    finds later: the transformer would compute in another precision and the numbers would not be
    comparable with the ones from here, while everything still ran.

    It also has to exist at all. The attention of xformers has no float32 kernel on the cluster's
    cards, so a forward pass outside this context does not run slower, it raises. The renderer is
    unaffected either way, `Renderer.forward` carries cast_inputs=torch.float32 and 3DGEER disables
    autocast around itself, so every rendering is float32 whatever this returns.
    """
    amp_dtype = (
        torch.bfloat16
        if str(config.training.get("amp_dtype", "bf16")).lower() == "bf16"
        else torch.float16
    )
    amp_enabled = bool(config.training.get("use_amp", True)) and device.type == "cuda"
    if device.type != "cuda":
        return nullcontext()
    return torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled)


def score_ssim(
    pred: torch.Tensor, target: torch.Tensor, mask: Optional[torch.Tensor]
) -> torch.Tensor:
    """SSIM per rendered view, [b, v], over the same pixels the mse of score_views is taken on.

    One function for both resolutions, and it is handed the mask of its own resolution, so a row's
    psnr and ssim always describe the same pixel set. SSIM is a local statistic over an 11 by 11
    window, so masking it is masking the AVERAGE of the map, not the map itself: a window that
    straddles the edge of the valid region still sees the background on one side. That is the same
    compromise every masked SSIM in this project makes, and it is why the mask matters less to this
    number than to the mse.
    """
    b, v, c, h, w = pred.shape
    flat_mask = None if mask is None else mask.reshape(b * v, 1, h, w)
    values = ssim(pred.reshape(b * v, c, h, w), target.reshape(b * v, c, h, w), flat_mask)
    return values.reshape(b, v)


def coarse_camera(fxfycxcy: torch.Tensor, factor: int) -> torch.Tensor:
    """The same camera written in pixels of a `factor` times coarser image.

    fx, fy, cx, cy are lengths in pixels and scale with the resolution; alpha and beta are shape
    parameters of the projection and do not, which is why only the first four columns move.
    """
    coarse = fxfycxcy.clone()
    coarse[:, :4] /= factor
    return coarse


def _save_tensor_image(tensor: torch.Tensor, path: str) -> None:
    array = tensor.detach().cpu().clamp(0, 1).permute(1, 2, 0).numpy()
    array = (array * 255.0).round().astype(np.uint8)
    Image.fromarray(array).save(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", "-c", required=True)
    parser.add_argument("--set", "-s", action="append", nargs=2, default=[])
    args = parser.parse_args()

    config = load_config(args.config, args.set)
    config.inference = False
    device, rank, local_rank, world_size = setup_distributed()

    # Before anything draws a random number. Two runs that differ only in a config flag have to see
    # the same scenes with the same drawn cameras, or the difference between them is their draw and
    # not their subject. See EVALUATION_SEED for what this was like before.
    evaluation_seed = int(config.get("evaluation", edict()).get("seed", EVALUATION_SEED))
    seed_everything(evaluation_seed + rank)

    # An evaluation reports ONE row per scene: the rows are keyed by the trajectory index and the
    # first one wins, so every further pass over the same trajectory is rendered, scored and then
    # thrown away. data_repeat is a training device, it makes an epoch longer, and the training
    # config of this project sets it to 100; an evaluation that inherits it does a hundred times
    # the work and prints the numbers of the first pass. Forcing it to 1 cannot move any reported
    # number, because those come from the deduplicated rows, which are exactly the first pass.
    inherited_repeat = int(config.get("data_repeat", 1))
    config.data_repeat = 1
    dataloader = build_dataloader(config, rank, world_size)
    model = build_model(config, device, rank)
    if world_size > 1:
        device_ids = [local_rank] if device.type == "cuda" else None
        model = DDP(model, device_ids=device_ids)
    model.eval()

    out_dir = os.path.abspath(config.evaluation.out_dir)
    if rank == 0:
        os.makedirs(out_dir, exist_ok=True)

    max_batches = int(config.evaluation.get("max_batches", 0))
    save_examples = int(config.evaluation.get("save_examples", 8))
    # The fly through costs six times the frames that are scored and nothing here reads it, so it is
    # off unless the config asks. See ERayZer.forward.
    want_video = bool(config.evaluation.get("render_video", False))
    if rank == 0:
        print(
            f"Scoring {len(dataloader)} batches of {config.training.get('batch_size_per_gpu', 1)}"
            + (f", capped at {max_batches}" if max_batches > 0 else "")
            + (f" (data_repeat {inherited_repeat} ignored, see below)" if inherited_repeat != 1 else "")
            + (", with the fly through video" if want_video else "")
        )

    oracle_camera = bool(config.evaluation.get("oracle_camera", False))
    oracle_pose = bool(config.evaluation.get("oracle_pose", False))
    want_oracle = oracle_camera or oracle_pose
    oracle_scales: list = []
    oracle_moves: list = []
    if want_oracle and rank == 0:
        print(
            f"ORACLE RUN (camera={oracle_camera}, pose={oracle_pose}). {ORACLE_NOTE}"
        )
    # A fingerprint of what this run actually saw: the scenes, the frames and the camera drawn for
    # each. Two runs that print the same fingerprint looked at the same data, which is the thing
    # that has to be TRUE before their numbers may be subtracted, and the thing nobody could check
    # before. It is built from the batch, not from the config, so it catches a wandering draw, a
    # different view selection and a different sample order alike.
    fingerprint = hashlib.sha256()
    drawn_fovs: list = []
    batches_scored = 0
    mse_sum = torch.tensor(0.0, device=device)
    mse_lowres_sum = torch.tensor(0.0, device=device)
    image_count = torch.tensor(0.0, device=device)
    sample_rows: list[dict[str, Any]] = []
    # How many Gaussians per axis the head predicts, and therefore by how much the rendering is
    # finer than the images the tokenizer reads.
    factor = int(config.model.get("gs_per_pixel_sqrt", 1))

    with torch.no_grad():
        for batch_idx, batch in enumerate(dataloader):
            batch = {
                key: value.to(device, non_blocking=True) if torch.is_tensor(value) else value
                for key, value in batch.items()
            }
            with autocast_context(config, device):
                result = model(batch, render_video=want_video)
                if want_oracle:
                    # The oracle run scores a SECOND reconstruction, built with the truth in place
                    # of what the network predicted. The first pass above is what the pose
                    # alignment needs, and is thrown away otherwise.
                    camera_override, pose_override, pose_scale, camera_moved = oracle_overrides(
                        config, batch, result, model, device
                    )
                    oracle_scales.append(pose_scale)
                    if camera_moved is not None:
                        oracle_moves.append(camera_moved)
                    result = model(
                        batch,
                        render_video=want_video,
                        fxfycxcy_override=camera_override,
                        c2w_override=pose_override,
                    )

            pred = result.render.clamp(0, 1)
            target = result.get("target_image", batch["image"])
            if pred.shape[-2:] != target.shape[-2:]:
                # Same rule as train.compute_loss: with more than one Gaussian per pixel the score
                # is taken against the real high resolution frames the loader provides, never
                # against a blown up low resolution one, which would report a sharpness that was
                # never in the data.
                if int(config.model.get("gs_per_pixel_sqrt", 1)) > 1:
                    raise ValueError(
                        f"the rendering is {tuple(pred.shape[-2:])} and the target "
                        f"{tuple(target.shape[-2:])}; with model.gs_per_pixel_sqrt > 1 the target has "
                        "to be the high resolution image the loader provides as 'image_hr'"
                    )
                b, v = target.shape[:2]
                target = F.interpolate(
                    target.reshape(b * v, *target.shape[2:]),
                    size=pred.shape[-2:],
                    mode="bilinear",
                    align_corners=False,
                ).reshape(b, v, target.shape[2], pred.shape[-2], pred.shape[-1])

            camera_model = config.model.get("camera_model", "pinhole")
            b, v, c, h, w = pred.shape
            fxfycxcy = result.fxfycxcy_target.float().reshape(b * v, -1)
            mask = None
            if camera_model != "pinhole":  # same pixels as the training loss
                # One mask for training and evaluation, as far out as the renderer in the config reaches.
                mask = loss_render_mask(config, fxfycxcy, h, w).reshape(b, v, 1, h, w)
            mse_per_image = score_views(pred, target, mask)
            mse_sum += mse_per_image.sum()
            image_count += mse_per_image.numel()
            psnr_per_image = -10.0 * torch.log10(mse_per_image.clamp_min(1e-8))
            # On the very same pixels as the mse above, which is what makes the two columns of a
            # row one description of one rendering.
            ssim_per_image = score_ssim(pred, target, mask)

            # The same score at the token resolution, which is where every number this project
            # measured before the finer head existed was taken. The rendering is averaged down with
            # the box filter the loader uses between its own two resolutions, and it is scored
            # against the REAL coarse frame rather than against a resampling of the fine one, so the
            # column means what the old one meant. See LOWRES_CAVEAT for the two ways it does not.
            mse_lowres_per_image = ssim_lowres_per_image = None
            lowres_target = result.get("target_image_lowres")
            if factor > 1 and lowres_target is not None:
                pred_lowres = F.avg_pool2d(pred.reshape(b * v, c, h, w), factor).reshape(
                    b, v, c, h // factor, w // factor
                )
                mask_lowres = None
                if mask is not None:
                    low_h, low_w = h // factor, w // factor
                    coarse = coarse_camera(fxfycxcy, factor)
                    # The same function and the same config as above, so both columns of a run are
                    # masked by one convention; only the camera and the size are written coarser.
                    mask_lowres = loss_render_mask(config, coarse, low_h, low_w)
                    mask_lowres = mask_lowres.reshape(b, v, 1, low_h, low_w)
                coarse_target = lowres_target.to(pred_lowres).clamp(0, 1)
                mse_lowres_per_image = score_views(pred_lowres, coarse_target, mask_lowres)
                ssim_lowres_per_image = score_ssim(pred_lowres, coarse_target, mask_lowres)
                mse_lowres_sum += mse_lowres_per_image.sum()

            # The INPUT views, scored the same way on their own cameras. This is the number that
            # says WHERE the blur is: the Gaussians are pixel aligned to these views, so a blurry
            # input view means the representation itself cannot hold the detail, while a sharp
            # input view next to a blurry target view means the detail exists and the geometry
            # does not carry it to a new viewpoint. See model.render_input_views.
            input_scores = None
            if result.get("render_input") is not None:
                input_pred = result.render_input.clamp(0, 1)
                ib, iv = input_pred.shape[:2]
                input_target = result.input_image.to(input_pred).clamp(0, 1)
                input_mask = None
                if camera_model != "pinhole":
                    input_camera = result.fxfycxcy_input_px.float().reshape(ib * iv, -1)
                    input_mask = loss_render_mask(config, input_camera, h, w)
                    input_mask = input_mask.reshape(ib, iv, 1, h, w).to(input_pred.dtype)
                if result.get("input_data_mask") is not None:
                    data_mask_in = result.input_data_mask.to(input_pred)
                    input_mask = data_mask_in if input_mask is None else input_mask * data_mask_in
                input_mse = score_views(input_pred, input_target, input_mask)
                input_scores = {
                    "psnr_input": -10.0 * torch.log10(input_mse.clamp_min(1e-8)),
                    "ssim_input": score_ssim(input_pred, input_target, input_mask),
                }
                if factor > 1 and result.get("input_image_lowres") is not None:
                    down = F.avg_pool2d(
                        input_pred.reshape(ib * iv, c, h, w), factor
                    ).reshape(ib, iv, c, h // factor, w // factor)
                    low_target = result.input_image_lowres.to(down).clamp(0, 1)
                    low_mask = None
                    if input_mask is not None:
                        low_mask = F.avg_pool2d(
                            input_mask.reshape(ib * iv, 1, h, w), factor
                        ).reshape(ib, iv, 1, h // factor, w // factor)
                    low_mse = score_views(down, low_target, low_mask)
                    input_scores["psnr_input_lowres"] = -10.0 * torch.log10(low_mse.clamp_min(1e-8))
                    input_scores["ssim_input_lowres"] = score_ssim(down, low_target, low_mask)

            for sample_idx in range(pred.shape[0]):
                scene_id = int(batch["index"][sample_idx, 0, 1].detach().cpu().item())
                sample_mse = float(mse_per_image[sample_idx].mean().detach().cpu().item())
                sample_psnr = float(psnr_per_image[sample_idx].mean().detach().cpu().item())
                rpa = evaluate_camera_pose_metrics(
                    batch["c2w"][sample_idx].detach(),
                    result.c2w[sample_idx].detach(),
                )
                row = {
                    "basename": f"{scene_id:06d}",
                    "mse": sample_mse,
                    "psnr": sample_psnr,
                    "ssim": float(ssim_per_image[sample_idx].mean().detach().cpu().item()),
                    **rpa,
                }
                if mse_lowres_per_image is not None:
                    low = mse_lowres_per_image[sample_idx]
                    row["mse_lowres"] = float(low.mean().detach().cpu().item())
                    row["psnr_lowres"] = float(
                        (-10.0 * torch.log10(low.clamp_min(1e-8))).mean().detach().cpu().item()
                    )
                    row["ssim_lowres"] = float(
                        ssim_lowres_per_image[sample_idx].mean().detach().cpu().item()
                    )
                if input_scores is not None:
                    for key, values in input_scores.items():
                        row[key] = float(values[sample_idx].mean().detach().cpu().item())
                sample_rows.append(row)

            if rank == 0 and batch_idx < save_examples:
                sample_dir = os.path.join(out_dir, f"sample_{batch_idx:04d}")
                os.makedirs(sample_dir, exist_ok=True)
                for view_idx in range(pred.shape[1]):
                    _save_tensor_image(pred[0, view_idx], os.path.join(sample_dir, f"pred_{view_idx:02d}.png"))
                    _save_tensor_image(target[0, view_idx], os.path.join(sample_dir, f"target_{view_idx:02d}.png"))

            fingerprint.update(batch["index"].detach().cpu().numpy().tobytes())
            for key in ("aug_fov_true", "aug_alpha_true", "aug_model"):
                if key in batch:
                    values = batch[key].detach().cpu().float()
                    fingerprint.update(np.round(values.numpy(), 5).tobytes())
                    if key == "aug_fov_true":
                        drawn_fovs.extend(values.flatten().tolist())

            batches_scored = batch_idx + 1
            if max_batches > 0 and batch_idx + 1 >= max_batches:
                break

    if world_size > 1:
        dist.all_reduce(mse_sum, op=dist.ReduceOp.SUM)
        dist.all_reduce(mse_lowres_sum, op=dist.ReduceOp.SUM)
        dist.all_reduce(image_count, op=dist.ReduceOp.SUM)
        gathered_rows: list[list[dict[str, Any]]] = [None for _ in range(world_size)]  # type: ignore[list-item]
        dist.all_gather_object(gathered_rows, sample_rows)
        sample_rows = [row for rows in gathered_rows for row in rows]

    if rank == 0:
        unique_rows = {}
        for row in sample_rows:
            unique_rows.setdefault(row["basename"], row)
        sample_rows = sorted(unique_rows.values(), key=lambda row: row["basename"])
        num_views = int(config.training.get("num_views", 0))
        dedup_image_count = len(sample_rows) * num_views
        raw_mse = (mse_sum / image_count.clamp_min(1)).item()
        raw_psnr = -10.0 * np.log10(max(raw_mse, 1e-8))
        avg_sample_mse = float(np.mean([row["mse"] for row in sample_rows])) if sample_rows else raw_mse
        avg_sample_psnr = float(np.mean([row["psnr"] for row in sample_rows])) if sample_rows else raw_psnr
        avg_sample_ssim = float(np.mean([row["ssim"] for row in sample_rows])) if sample_rows else 0.0
        mse = avg_sample_mse
        psnr = avg_sample_psnr
        num_images = dedup_image_count if sample_rows else int(image_count.item())
        avg_rpa = {
            key: float(np.mean([row[key] for row in sample_rows])) if sample_rows else 0.0
            for key in ["RPA@5", "RPA@15", "RPA@30"]
        }
        has_lowres = bool(sample_rows) and "psnr_lowres" in sample_rows[0]
        avg_sample_mse_lowres = (
            float(np.mean([row["mse_lowres"] for row in sample_rows])) if has_lowres else 0.0
        )
        avg_sample_psnr_lowres = (
            float(np.mean([row["psnr_lowres"] for row in sample_rows])) if has_lowres else 0.0
        )
        avg_sample_ssim_lowres = (
            float(np.mean([row["ssim_lowres"] for row in sample_rows])) if has_lowres else 0.0
        )
        # Whatever the input view scoring produced, averaged the same way as everything else. The
        # keys are whatever ERayZer put there, so the coarse pair appears only when it exists.
        input_keys = [
            key
            for key in ("psnr_input", "ssim_input", "psnr_input_lowres", "ssim_input_lowres")
            if sample_rows and key in sample_rows[0]
        ]
        input_means = {key: float(np.mean([row[key] for row in sample_rows])) for key in input_keys}
        # Which resolution the plain psnr belongs to, so a table of several runs cannot silently mix
        # a 256 pixel number with a 512 pixel one.
        render_size = int(config.model.image_tokenizer.image_size) * factor
        summary_path = os.path.join(out_dir, "metrics.txt")
        with open(summary_path, "w", encoding="utf-8") as handle:
            handle.write(f"gs_per_pixel_sqrt: {factor}\n")
            handle.write(f"render_size: {render_size}\n")
            # What was measured, so two runs can be shown to be the same measurement before their
            # numbers are compared. scenes is the count that matters: a row is one scene.
            handle.write(f"scenes: {len(sample_rows)}\n")
            handle.write(f"batches_scored: {batches_scored}\n")
            handle.write(f"max_batches: {max_batches}\n")
            handle.write(f"data_repeat_ignored: {inherited_repeat}\n")
            handle.write(f"render_video: {want_video}\n")
            handle.write(f"mse: {mse:.8f}\n")
            handle.write(f"psnr: {psnr:.4f}\n")
            handle.write(f"ssim: {avg_sample_ssim:.4f}\n")
            if has_lowres:
                handle.write(f"mse_lowres: {avg_sample_mse_lowres:.8f}\n")
                handle.write(f"psnr_lowres: {avg_sample_psnr_lowres:.4f}\n")
                handle.write(f"ssim_lowres: {avg_sample_ssim_lowres:.4f}\n")
                handle.write(f"lowres_size: {render_size // factor}\n")
            handle.write(f"seed: {evaluation_seed}\n")
            handle.write(f"data_fingerprint: {fingerprint.hexdigest()[:16]}\n")
            if drawn_fovs:
                handle.write(f"drawn_fov_mean: {sum(drawn_fovs)/len(drawn_fovs):.4f}\n")
                handle.write(f"# {DRAW_NOTE}\n")
            handle.write(f"oracle_camera: {oracle_camera}\n")
            handle.write(f"oracle_pose: {oracle_pose}\n")
            if want_oracle:
                known = [s for s in oracle_scales if s is not None]
                if known:
                    handle.write(f"oracle_pose_align_scale: {sum(known)/len(known):.6f}\n")
                if oracle_moves:
                    for key in oracle_moves[0]:
                        mean_move = sum(m[key] for m in oracle_moves) / len(oracle_moves)
                        handle.write(f"oracle_camera_moved_{key}: {mean_move:.6f}\n")
                handle.write(f"# {ORACLE_NOTE}\n")
            for key in input_keys:
                handle.write(f"{key}: {input_means[key]:.4f}\n")
            if "psnr_input" in input_means:
                # The number the diagnosis is for: how much is lost going from a view the Gaussians
                # were built on to a view they were not.
                handle.write(f"psnr_novel_view_cost: {input_means['psnr_input'] - psnr:.4f}\n")
                handle.write(f"# {INPUT_VIEW_NOTE}\n")
            handle.write(f"RPA@5: {avg_rpa['RPA@5']:.6f}\n")
            handle.write(f"RPA@15: {avg_rpa['RPA@15']:.6f}\n")
            handle.write(f"RPA@30: {avg_rpa['RPA@30']:.6f}\n")
            handle.write(f"num_images: {num_images}\n")
            if has_lowres:
                handle.write(f"\n# {lowres_caveat(config)}\n")
        csv_path = os.path.join(out_dir, "summary.csv")
        with open(csv_path, "w", encoding="utf-8", newline="") as handle:
            fieldnames = ["basename", "mse", "psnr", "ssim", "RPA@5", "RPA@15", "RPA@30"]
            if has_lowres:
                fieldnames = (
                    fieldnames[:4] + ["mse_lowres", "psnr_lowres", "ssim_lowres"] + fieldnames[4:]
                )
            fieldnames = fieldnames[:-3] + input_keys + fieldnames[-3:]
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()

            def formatted(row: Dict[str, Any]) -> Dict[str, str]:
                out = {
                    "basename": row["basename"],
                    "mse": f"{row['mse']:.8f}",
                    "psnr": f"{row['psnr']:.4f}",
                    "ssim": f"{row['ssim']:.4f}",
                    "RPA@5": f"{row['RPA@5']:.6f}",
                    "RPA@15": f"{row['RPA@15']:.6f}",
                    "RPA@30": f"{row['RPA@30']:.6f}",
                }
                if has_lowres:
                    out["mse_lowres"] = f"{row['mse_lowres']:.8f}"
                    out["psnr_lowres"] = f"{row['psnr_lowres']:.4f}"
                    out["ssim_lowres"] = f"{row['ssim_lowres']:.4f}"
                for key in input_keys:
                    out[key] = f"{row[key]:.4f}"
                return out

            for row in sample_rows:
                writer.writerow(formatted(row))
            handle.write("\n")
            writer.writerow(
                formatted(
                    {
                        "basename": "average",
                        "mse": avg_sample_mse,
                        "psnr": avg_sample_psnr,
                        "ssim": avg_sample_ssim,
                        "mse_lowres": avg_sample_mse_lowres,
                        "psnr_lowres": avg_sample_psnr_lowres,
                        "ssim_lowres": avg_sample_ssim_lowres,
                        **input_means,
                        **avg_rpa,
                    }
                )
            )
        print(f"Evaluation written to {out_dir}")
        print(f"seed={evaluation_seed}, data_fingerprint={fingerprint.hexdigest()[:16]}")
        if drawn_fovs:
            print(f"note: {DRAW_NOTE}")
        print(
            f"mse={mse:.8f}, psnr={psnr:.4f}, ssim={avg_sample_ssim:.4f} "
            f"at {render_size} px, num_images={num_images}"
        )
        if has_lowres:
            print(
                f"mse_lowres={avg_sample_mse_lowres:.8f}, psnr_lowres={avg_sample_psnr_lowres:.4f}, "
                f"ssim_lowres={avg_sample_ssim_lowres:.4f} at {render_size // factor} px"
            )
            print(f"note: {lowres_caveat(config)}")
        if "psnr_input" in input_means:
            print(
                f"input views: psnr_input={input_means['psnr_input']:.4f}, "
                f"ssim_input={input_means['ssim_input']:.4f}"
                + (
                    f", psnr_input_lowres={input_means['psnr_input_lowres']:.4f}, "
                    f"ssim_input_lowres={input_means['ssim_input_lowres']:.4f}"
                    if "psnr_input_lowres" in input_means
                    else ""
                )
            )
            print(
                f"novel view cost: {input_means['psnr_input'] - psnr:+.4f} dB from the views the "
                "Gaussians were built on to the views they were not"
            )
            print(f"note: {INPUT_VIEW_NOTE}")

    cleanup_distributed()


if __name__ == "__main__":
    main()
