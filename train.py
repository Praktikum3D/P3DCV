from __future__ import annotations

import argparse
import importlib
import inspect
import math
import os
import random
import time
from contextlib import nullcontext
from typing import Any, Dict, Iterable, Optional, Tuple

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
import yaml
from easydict import EasyDict as edict
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler

import erayzer_core  # noqa: F401  # registers model.* and utils.* aliases
from erayzer_core.losses import PerceptualLoss
from erayzer_core.model.utils_gaussian import UCM_MODELS, camera_theta, loss_render_mask
from training.camera_augmentation import MODEL_CODES
from training.datasets import build_dataset as build_config_dataset
from training.epipolar_losses import epipolar_losses
from training.self_refine import self_refine_loss
from training.line_geometry import DEFAULT_TRIM, plumbline_residual_mean


def _to_edict(value: Any) -> Any:
    if isinstance(value, dict):
        return edict({k: _to_edict(v) for k, v in value.items()})
    if isinstance(value, list):
        return [_to_edict(v) for v in value]
    return value


def _to_plain(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _to_plain(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_to_plain(v) for v in value]
    return value


def _parse_value(value: str) -> Any:
    lowered = value.lower()
    if lowered == "true":
        return True
    if lowered == "false":
        return False
    if lowered in {"none", "null"}:
        return None
    if value.startswith("["):  # a list, e.g. -s training.epipolar.sampson.ramp [2000,4000]
        return yaml.safe_load(value)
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


def is_rank0(rank: int) -> bool:
    return rank == 0


def worker_init_fn(worker_id: int) -> None:
    seed = (torch.initial_seed() + worker_id) % 2**32
    random.seed(seed)
    np.random.seed(seed)


def build_model(config: edict, device: torch.device, rank: int) -> torch.nn.Module:
    module_name, class_name = config.model.class_name.rsplit(".", 1)
    model_cls = importlib.import_module(module_name).__dict__[class_name]
    model = model_cls(config).to(device)

    resume_ckpt = config.training.get("resume_ckpt")
    if resume_ckpt and str(resume_ckpt).lower() != "none":
        checkpoint = torch.load(resume_ckpt, map_location=device)
        state_dict = checkpoint.get("model", checkpoint)
        state_dict = {
            key.removeprefix("module."): value
            for key, value in state_dict.items()
        }
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        if is_rank0(rank):
            print(f"Loaded checkpoint: {resume_ckpt}")
        if missing and is_rank0(rank):
            print(f"Missing keys: {len(missing)}")
        if unexpected and is_rank0(rank):
            print(f"Unexpected keys: {len(unexpected)}")
    return model


def make_dataloader(
    dataset: torch.utils.data.Dataset,
    config: edict,
    rank: int,
    world_size: int,
) -> DataLoader:
    training = config.training
    sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=True) if world_size > 1 else None
    num_workers = int(training.get("num_workers", 4))
    dataloader_kwargs = {}
    if num_workers > 0:
        dataloader_kwargs["persistent_workers"] = True
        dataloader_kwargs["prefetch_factor"] = int(training.get("prefetch_factor", 8))
    dataloader = DataLoader(
        dataset,
        batch_size=int(training.batch_size_per_gpu),
        shuffle=sampler is None,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=True,
        worker_init_fn=worker_init_fn,
        **dataloader_kwargs,
    )
    return dataloader


def build_dataloader(config: edict, rank: int, world_size: int) -> Tuple[torch.utils.data.Dataset, DataLoader]:
    dataset = build_config_dataset(config, split="train")
    dataloader = make_dataloader(dataset, config, rank, world_size)
    return dataset, dataloader


# The camera heads of the model: canonical_k_head predicts the focal length, alpha_head the (E)UCM
# alpha and beta_head the EUCM beta (alpha_head only exists for model.camera_model in UCM_MODELS,
# beta_head only for eucm). Matching the names as substrings keeps the partition working through the
# module. prefix of DDP and the pose_predictor. prefix of PoseEstimator.
CAMERA_HEAD_NAMES = ("canonical_k_head", "alpha_head", "beta_head")


def is_camera_parameter(name: str) -> bool:
    """True for a parameter of one of the camera heads, see CAMERA_HEAD_NAMES."""
    return any(head in name for head in CAMERA_HEAD_NAMES)


def configure_optimizer(
    model: torch.nn.Module,
    weight_decay: float,
    learning_rate: float,
    betas: tuple[float, float],
) -> torch.optim.Optimizer:
    param_dict = {name: param for name, param in model.named_parameters() if param.requires_grad}
    # The camera heads become their own groups so the learning rate schedule can treat them separately.
    # Within each half the split by dimension decides the weight decay exactly as it did before.
    decay_params, nodecay_params, camera_decay_params, camera_nodecay_params = [], [], [], []
    for name, param in param_dict.items():
        camera = is_camera_parameter(name)
        if param.dim() >= 2:
            (camera_decay_params if camera else decay_params).append(param)
        else:
            (camera_nodecay_params if camera else nodecay_params).append(param)
    candidates = [
        {"name": "decay", "params": decay_params, "weight_decay": weight_decay},
        {"name": "nodecay", "params": nodecay_params, "weight_decay": 0.0},
        {"name": "camera_decay", "params": camera_decay_params, "weight_decay": weight_decay},
        {"name": "camera_nodecay", "params": camera_nodecay_params, "weight_decay": 0.0},
    ]
    # Fused AdamW rejects empty groups, and train/lr logs param_groups[0], which stays the main decay group.
    optim_groups = [group for group in candidates if len(group["params"]) > 0]
    fused_available = "fused" in inspect.signature(torch.optim.AdamW).parameters
    try:
        first_param = next(model.parameters())
    except StopIteration:
        first_param = None
    extra_args = {"fused": True} if fused_available and first_param is not None and first_param.is_cuda else {}
    return torch.optim.AdamW(optim_groups, lr=learning_rate, betas=betas, **extra_args)


def get_job_overview(
    *,
    num_gpus: int,
    num_epochs: int,
    num_train_samples: int,
    batch_size_per_gpu: int,
    grad_accum_steps: int,
    max_fwdbwd_passes: int,
) -> edict:
    batch_size_per_fwdbwd_pass = batch_size_per_gpu * num_gpus
    num_fwdbwd_passes_per_epoch = max(1, int(num_train_samples / batch_size_per_fwdbwd_pass))
    batch_size_per_param_update = batch_size_per_fwdbwd_pass * grad_accum_steps
    num_param_updates_per_epoch = max(1, int(num_fwdbwd_passes_per_epoch / grad_accum_steps))
    num_epochs = min(num_epochs, int(max_fwdbwd_passes / num_fwdbwd_passes_per_epoch) + 1)
    return edict(
        batch_size_per_fwdbwd_pass=batch_size_per_fwdbwd_pass,
        batch_size_per_param_update=batch_size_per_param_update,
        num_fwdbwd_passes_per_epoch=num_fwdbwd_passes_per_epoch,
        num_param_updates_per_epoch=num_param_updates_per_epoch,
        num_fwdbwd_passes=num_fwdbwd_passes_per_epoch * num_epochs,
        num_param_updates=num_param_updates_per_epoch * num_epochs,
        num_epochs=num_epochs,
    )


def fwdbwd_passes_to_param_updates(fwdbwd_passes: int, grad_accum_steps: int) -> int:
    """Forward/backward passes, the unit of max_fwdbwd_passes, into the steps the scheduler counts.

    The scheduler ticks once per accumulation cycle, that is once every grad_accum_steps passes, and
    it also ticks when the optimizer step of that cycle is skipped for a bad gradient norm. Its unit is
    therefore the attempted parameter update, which is what warmup counts too, not the update that
    really happened. The two differ whenever a step is skipped, so param_update_step runs behind it.
    """
    fwdbwd_passes = max(0, int(fwdbwd_passes))
    grad_accum_steps = max(1, int(grad_accum_steps))
    return -(-fwdbwd_passes // grad_accum_steps)


def camera_lr_notice(camera_lr_scale: float, camera_lr_decay_updates: int, warmup_steps: int) -> str | None:
    """What to print at startup about the camera head schedule, or None when it is the default one.

    A decay shorter than the warmup would leave the camera heads at a near zero learning rate for
    their whole life and then freeze them, which looks exactly like a working run in the log.
    """
    if float(camera_lr_scale) == 1.0 and int(camera_lr_decay_updates) <= 0:
        return None
    notice = f"camera heads: lr scale {float(camera_lr_scale)}"
    if int(camera_lr_decay_updates) <= 0:
        return notice + ", no decay"
    notice += f", cosine decay to zero over {int(camera_lr_decay_updates)} scheduler steps"
    if int(camera_lr_decay_updates) <= int(warmup_steps):
        notice = (
            f"WARNING: {notice}, which ends at or before the warmup of {int(warmup_steps)} steps, "
            "so the camera heads never see more than the warmup learning rate"
        )
    return notice


def configure_lr_scheduler(
    optimizer: torch.optim.Optimizer,
    total_train_steps: int,
    warmup_steps: int,
    scheduler_type: str = "cosine",
    camera_lr_scale: float = 1.0,
    camera_lr_decay_updates: int = 0,
) -> torch.optim.lr_scheduler.LambdaLR:
    """Warmup plus decay for every group, with an extra factor on the camera head groups.

    The camera learning rate is camera_lr(t) = lr(t) * camera_lr_scale * decay(t) with a cosine decay
    from 1 to 0 over camera_lr_decay_updates scheduler steps and exactly 0 afterwards. The focal
    length and the UCM alpha reach their correct value early and drift away over the rest of a long
    run, so freezing them after the healthy phase keeps them there. camera_lr_decay_updates counts
    scheduler steps like warmup_steps does, one per accumulation cycle and also for a cycle whose
    optimizer step is skipped, not forward/backward passes.
    """
    total_train_steps = max(1, int(total_train_steps))
    warmup_steps = max(0, int(warmup_steps))
    camera_lr_scale = float(camera_lr_scale)
    camera_lr_decay_updates = max(0, int(camera_lr_decay_updates))

    def lr_lambda(current_step: int) -> float:
        if warmup_steps > 0 and current_step < warmup_steps:
            return float(current_step) / float(max(1, warmup_steps))
        if scheduler_type == "constant":
            return 1.0
        progress = float(current_step - warmup_steps) / float(max(1, total_train_steps - warmup_steps))
        progress = min(max(progress, 0.0), 1.0)
        if scheduler_type == "linear":
            return max(0.0, 1.0 - progress)
        if scheduler_type == "cosine":
            return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))
        raise ValueError(f"Unsupported training.scheduler_type: {scheduler_type}")

    def camera_lr_lambda(current_step: int) -> float:
        factor = lr_lambda(current_step)
        if camera_lr_decay_updates > 0:
            if current_step >= camera_lr_decay_updates:
                return 0.0
            factor = factor * 0.5 * (1.0 + math.cos(math.pi * float(current_step) / float(camera_lr_decay_updates)))
        if camera_lr_scale != 1.0:
            factor = factor * camera_lr_scale
        return factor

    # One lambda per group, in the order of optimizer.param_groups. With the defaults the camera
    # lambda returns the very same floats as the base one, so nothing about training changes.
    lr_lambdas = [
        camera_lr_lambda if str(group.get("name", "")).startswith("camera") else lr_lambda
        for group in optimizer.param_groups
    ]
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambdas)


def build_loss_modules(config: edict, device: torch.device) -> edict:
    modules = edict()
    if float(config.training.get("perceptual_loss_weight", 0.0)) > 0.0:
        modules.perceptual = PerceptualLoss(
            weight_path=config.training.get("perceptual_loss_weight_path")
        ).to(device)
    return modules


def plumbline_loss(result: edict, config: edict) -> torch.Tensor:
    """The plumb line residual of the input views under the PREDICTED camera, a scalar, or None.

    The pixels of one straight 3D line have coplanar viewing rays through the projection centre, and
    whether they do is decided by the intrinsics alone (`training/line_geometry.py` derives it). So
    this term scores the predicted focal length, alpha and beta against the lines the loader found,
    with no ground truth camera and no reprojection anywhere, and its gradient reaches the camera
    heads directly rather than through the rendering.

    Returns None, and costs nothing at all, unless `training.line_loss_weight` is positive AND the
    batch carried lines (`dataset.detect_lines`); then the caller adds weight * residual to the loss.

    The lines come off `result.input_line_pixels`, which the model gathered with the same `input_idx`
    it gathered the images with, and the intrinsics off `result.fxfycxcy_input`, before any detach,
    normalised by the image size exactly as `cam_info_to_plucker` receives them.

    Autocast has to be switched OFF, not just cast away
    ---------------------------------------------------
    `compute_loss` runs inside the training step's `torch.autocast`, and autocast is not a property
    of the tensors, it is a property of the operation: it re-casts the inputs of every einsum it
    sees back to bf16, so calling `.float()` on the arguments achieves nothing at all. The residual
    is a ratio of two eigenvalues of a scatter matrix whose off plane part is the small difference
    of large nearly equal numbers, which is exactly the quantity bf16's eight mantissa bits destroy.
    Measured on synthetic coplanar lines, residual at the camera that produced them:

        float32                4.3e-8
        inside bf16 autocast   7.9e-4

    That noise floor is fourteen times the signal this term carries on real data (about 5.5e-5), it
    is NOT a constant offset, and it inverts: under autocast the residual came out LOWER at a wrong
    camera than at the right one and the focal length gradient at f times 1.25 pointed away from the
    truth. A line loss built like that would inject noise with a wrong sign into the camera heads,
    which is worse than no term at all. So the whole evaluation runs inside an explicit
    `torch.autocast(..., enabled=False)` block, and `tests/test_line_opt.py` pins it by running this
    function under bf16 autocast and checking both the floor and the gradient sign.

    That guard covers the forward only. Autograd replays the recorded nodes under whatever autocast
    context is active when `backward` is called, so a backward taken INSIDE an autocast block runs
    these einsums in bf16 after all, measurably: the focal length gradient at f times 0.8 comes out
    +2.8e-4 on the cpu where it should be -2.0e-3, with the sign flipped. `main` already takes its
    backward outside the `with autocast_ctx` block, which is what makes the term sound in the real
    training step, and a test pins that placement so a refactor cannot quietly undo it.

    Trimmed per sample, not per batch
    ---------------------------------
    `plumbline_residual_mean` trims the worst lines over all its leading dimensions at once, which
    across a batch means the worst lines of the WORST sample go first. That is backwards: the sample
    whose predicted camera is furthest off is the one whose lines score highest, so a global trim
    silences precisely the gradient the term exists to deliver. Each sample is therefore trimmed and
    averaged on its own and the scalars are averaged afterwards, which leaves every sample with the
    same weight whatever its camera is doing. Within one sample the trim still does its job of
    dropping the chains that joined two different objects.

    A pinhole `model.camera_model` is a degenerate case worth naming: the rays of ANY set of
    collinear pixels are coplanar under a pinhole camera, so the residual is zero whatever the focal
    length is and this term teaches nothing. It stays switched on for pinhole only because turning it
    into an error would be a surprise in a sweep; the number it logs is the honest zero.

    The detection resolution decides whether this term helps or hurts, and how much
    -------------------------------------------------------------------------------
    `dataset.line_native_size` is the setting the term stands or falls with. Measured over 32
    augmented samples from `data-sample`, ten views each with the five input views scored exactly as
    this function scores them, float32, perturbing the focal length to 1.0372 times the drawn one
    (the 188 degrees instead of 195 the trained model sits at) and asking which way the residual
    then wants to move it. "Wider" is the right answer:

        line_native_size              256      512      768   0 (1000)
        points wider, all samples   10/32    14/32    23/32      27/32
        drawn camera above 150 deg   0/14     4/14     9/14      11/14
        drawn camera above 180 deg    0/4      3/4      3/4        3/4
        mean residual at 1.0372    2.0e-4   8.8e-5   5.7e-5     3.4e-5
        seconds per sample, 10 views  1.1      2.9      5.8       14.9

    Read it honestly. At 256 the term is adversarial, 0 of 14 wide cameras: a line loss built on it
    would push the field of view AWAY from 195 degrees, which is the failure it is meant to fix. The
    dataset's default of 512 is barely better than a coin toss on the wide cameras, 4 of 14. Only
    from 768 does the majority point the right way, and even there it is 9 of 14, not a clean
    signal; the full 1000 reaches 11 of 14 at two and a half times the cost. A null result from a
    sieve run should therefore be read as "the signal at this operating point is weak", not as "the
    loss is broken".

    The cost column is why `dataset.line_cache_dir` exists and why nothing in it needs paying any
    more. Detection is camera independent, so `scripts/precompute_lines.py` does it once per source
    frame on a CPU only job and the loader keeps only the mapping. A sieve run then takes the BEST
    row of this table, the native one, for free: measured end to end over ten view samples, a cached
    sample costs 0.225 s against 0.275 s with the lines switched off entirely, which is to say the
    lines cost nothing measurable, against 11.95 s detecting natively in the step. So set
    `-s dataset.line_cache_dir <dir>` and leave `line_native_size` alone; it only applies to frames
    that miss the cache.

    An earlier version of this table, over 12 samples of 4 views, reported 10/12 and 6/6 at 768. The
    numbers above supersede it: a reviewer's independent reproduction on different frames came out
    near 4/8, the pooled measurement lands between the two, and the small sample was luck. The scene
    diversity here is 16 frames of one environment, so what is really varying is the drawn camera.

    A last contrast worth keeping: on UNAUGMENTED full frames the same measurement favoured 512
    (`training/tartanair_dataset.py`). The augmentation resamples the view and costs the detection a
    step of sharpness on top of everything else.
    """
    weight = float(config.training.get("line_loss_weight", 0.0))
    if weight <= 0.0 or "input_line_pixels" not in result:
        return None
    pixels = result.input_line_pixels                               # [b, v_input, n_max, K, 2]
    intrinsics = result.fxfycxcy_input                              # [b, v_input, d]
    h, w = result.image.shape[-2:]
    camera_model = config.model.get("camera_model", "pinhole")
    trim = float(config.training.get("line_loss_trim", DEFAULT_TRIM))

    with torch.autocast(device_type=pixels.device.type, enabled=False):
        pixels = pixels.float()
        intrinsics = intrinsics.float()[:, :, None, :]              # [b, v_input, 1, d], one per line
        per_sample = [
            plumbline_residual_mean(
                intrinsics[i],
                camera_model,
                pixels[i],
                (int(h), int(w)),
                normalized_intrinsics=True,
                trim=trim,
            )
            for i in range(pixels.shape[0])
        ]
        return torch.stack(per_sample).mean()


def compute_loss(result: edict, batch: Dict[str, torch.Tensor], config: edict, loss_modules: edict, step: int = 0) -> edict:
    pred = result.render.clamp(0.0, 1.0)
    target = result.get("target_image", batch["image"])
    if pred.shape[-2:] != target.shape[-2:]:
        b, v = target.shape[:2]
        target = F.interpolate(
            target.reshape(b * v, *target.shape[2:]),
            size=pred.shape[-2:],
            mode="bilinear",
            align_corners=False,
        ).reshape(b, v, target.shape[2], pred.shape[-2], pred.shape[-1])

    inside = 1.0
    camera_model = config.model.get("camera_model", "pinhole")
    b, v, _, h, w = pred.shape

    # With camera augmentation a view also has pixels its own camera never saw, the black outside of
    # the resampled image. Those carry no target either, so the loss counts the intersection of what
    # the predicted camera can render and what the data actually holds. Both masks are constants.
    # Resolved first, because its presence also tells loss_render_mask that the static image circle
    # guessed from the dataset name no longer applies.
    data_mask = result.get("target_data_mask")
    if data_mask is None and "data_mask" in batch and batch["data_mask"].shape[1] == v:
        data_mask = batch["data_mask"]
    if data_mask is not None:
        data_mask = data_mask.detach().to(device=pred.device, dtype=pred.dtype)

    mask = None
    if camera_model != "pinhole":
        # Only pixels the camera can render count, for fisheye data only inside the image circle, and only as
        # far out as the renderer in use reaches. Everything the renderer leaves at the background colour has
        # no gradient and must not contribute to the loss, which is why loss_render_mask stops at 90 degrees
        # unless 3DGEER assigns its tiles by projection. The evaluation scores the very same pixels.
        fxfycxcy = result.fxfycxcy_target.detach().float().reshape(b * v, -1)
        mask = loss_render_mask(config, fxfycxcy, h, w, has_data_mask=data_mask is not None)
        mask = mask.reshape(b, v, 1, h, w).to(pred.dtype)

    if data_mask is not None:
        mask = data_mask if mask is None else mask * data_mask

    if mask is not None:
        pred, inside = pred * mask + target * (1 - mask), max(mask.mean().item(), 1e-3)
    mse = F.mse_loss(pred, target) / inside
    l1 = F.l1_loss(pred, target) / inside
    perceptual = pred.new_tensor(0.0)
    if hasattr(loss_modules, "perceptual"):
        b, v, c, h, w = pred.shape
        perceptual = loss_modules.perceptual(
            pred.reshape(b * v, c, h, w),
            target.reshape(b * v, c, h, w),
        )
    loss = float(config.training.get("l2_loss_weight", 1.0)) * mse
    loss = loss + float(config.training.get("l1_loss_weight", 0.0)) * l1
    loss = loss + float(config.training.get("perceptual_loss_weight", 0.0)) * perceptual
    # Off by default, and then not even added: with line_loss_weight at 0 the loss tensor is the very
    # same one the run produced before this term existed, down to the last bit.
    residual = plumbline_loss(result, config)
    line_residual = pred.new_tensor(0.0) if residual is None else residual.detach().to(pred.dtype)
    if residual is not None:
        loss = loss + float(config.training.line_loss_weight) * residual
    # training.epipolar (training/epipolar_losses.py): off unless a term has a positive weight, and
    # then not even evaluated, so the loss above is untouched.
    epi = epipolar_losses(result, batch, config.training.get("epipolar"), camera_model, step)
    epi_stats = {}
    if epi is not None:
        loss = loss + epi["total"].to(loss.dtype)
        epi_stats = {f"epi_{k}": v.detach() for k, v in epi.items()}
    # training.self_refine (training/self_refine.py): off unless it has a positive weight
    teacher = self_refine_loss(result, batch, config.training.get("self_refine"), camera_model, step)
    if teacher is not None:
        loss = loss + teacher["total"].to(loss.dtype)
        epi_stats.update({f"epi_teacher_{k}": v.detach() for k, v in teacher.items()})
    psnr = -10.0 * torch.log10(mse.clamp_min(1e-8))
    return edict(
        **epi_stats,
        loss=loss,
        mse=mse.detach(),
        l1=l1.detach(),
        perceptual=perceptual.detach(),
        psnr=psnr.detach(),
        mask_fraction=pred.new_tensor(inside),
        line_residual=line_residual,
    )


def save_checkpoint(
    path: str,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    lr_scheduler: torch.optim.lr_scheduler.LambdaLR,
    fwdbwd_pass_step: int,
    param_update_step: int,
    config: edict,
    ema: Optional[dict] = None,
) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    module = model.module if isinstance(model, DDP) else model
    state = {
        "model": module.state_dict(),
        "optimizer": optimizer.state_dict(),
        "lr_scheduler": lr_scheduler.state_dict(),
        "step": fwdbwd_pass_step,
        "fwdbwd_pass_step": fwdbwd_pass_step,
        "param_update_step": param_update_step,
        "config": _to_plain(config),
    }
    if ema is not None:
        state["ema"] = ema
    torch.save(state, path)


def ema_model_state(model: torch.nn.Module, ema: dict) -> dict:
    """The model's state dict with every averaged floating point entry replaced by its EMA."""
    module = model.module if isinstance(model, DDP) else model
    return {
        key: ema[key].to(value.dtype) if key in ema else value
        for key, value in module.state_dict().items()
    }


@torch.no_grad()
def update_ema(model: torch.nn.Module, ema: dict, decay: float, num_updates: int) -> None:
    """Exponential moving average of the weights, with the usual warm start of the decay."""
    module = model.module if isinstance(model, DDP) else model
    decay = min(decay, (1.0 + num_updates) / (10.0 + num_updates))
    for key, value in module.state_dict().items():
        if key in ema:
            ema[key].lerp_(value.detach().float(), 1.0 - decay)


def init_wandb(config: edict, rank: int):
    """Start a Weights & Biases run if training.wandb_project is set, else return None."""
    project = config.training.get("wandb_project")
    if not is_rank0(rank) or not project:
        return None
    key_file = config.training.get("wandb_key_file")
    if key_file and not os.environ.get("WANDB_API_KEY"):
        with open(os.path.expanduser(str(key_file)), "r", encoding="utf-8") as handle:
            for line in handle:
                name, _, value = line.strip().partition("=")
                if name == "WANDB_API_KEY" and value:
                    os.environ["WANDB_API_KEY"] = value.strip().strip("\"'")
    import wandb

    checkpoint_dir = os.path.abspath(config.training.checkpoint_dir)
    run_name = config.training.get("wandb_run_name") or os.path.basename(checkpoint_dir)
    # A fixed id per checkpoint folder makes a resumed job continue the same run.
    run_id = config.training.get("wandb_run_id") or run_name
    return wandb.init(
        project=str(project),
        name=str(run_name),
        id=str(run_id),
        resume="allow",
        dir=checkpoint_dir,
        config=_to_plain(config),
    )


def camera_stats(result: edict, camera_model: str) -> Dict[str, float]:
    """Mean predicted focal length (normalized by image width) and the FOV across the image width."""
    fx = result.fxfycxcy[:, 0].detach().float()
    alpha = result.fxfycxcy[:, 4].detach().float() if camera_model in UCM_MODELS else None
    beta = result.fxfycxcy[:, 5].detach().float() if camera_model == "eucm" else None
    fov = 2.0 * camera_theta(0.5 / fx.clamp_min(1e-6), camera_model, alpha, beta)
    stats = {"camera/fx_norm": fx.mean().item(), "camera/fov_deg": math.degrees(fov.mean().item())}
    if alpha is not None:
        stats["camera/alpha"] = alpha.mean().item()
    if beta is not None:
        stats["camera/beta"] = beta.mean().item()
    return stats


def aug_stats(
    result: edict, batch: Dict[str, torch.Tensor], camera_model: str
) -> Dict[str, float]:
    """How far the predicted camera is from the one the augmentation actually drew.

    Empty unless the batch carries `aug_fov_true`, so a run without camera augmentation logs exactly
    what it logged before. The true values are never fed to the model, they only score it here.
    The errors are reported overall and per drawn model, because a pinhole and a 195 degree fisheye
    are very different jobs and a single mean would hide which one fails.
    """
    if "aug_fov_true" not in batch:
        return {}

    # Everything is compared on the CPU: the batch fields arrive on the training device, the stats
    # end up as Python floats anyway, and a few scalars per batch cost nothing.
    fov_true = batch["aug_fov_true"].detach().float().flatten().cpu()           # [b]
    b = fov_true.shape[0]
    # [b*v_all, 4, 5 or 6] back to [b, v_all, .]. The views padded up to ten repeat the last image, so
    # their predictions belong to the same drawn camera and averaging over all of them is right.
    fxfycxcy = result.fxfycxcy.detach().float().reshape(b, -1, result.fxfycxcy.shape[-1])
    fx = fxfycxcy[..., 0].mean(dim=1)                                           # [b], mean over views
    # Without its extra intrinsics there is no (E)UCM camera to speak of, so the FOV falls back to the
    # pinhole one instead of asking camera_theta for an alpha and a beta that are not in the vector.
    usable = fxfycxcy.shape[-1] >= {"ucm": 5, "eucm": 6}.get(camera_model, 4)
    alpha = fxfycxcy[..., 4].mean(dim=1) if usable and camera_model in UCM_MODELS else None
    beta = fxfycxcy[..., 5].mean(dim=1) if usable and camera_model == "eucm" else None
    model_for_fov = camera_model if usable else "pinhole"
    fov_pred = torch.rad2deg(2.0 * camera_theta(0.5 / fx.clamp_min(1e-6), model_for_fov, alpha, beta))
    fov_err = (fov_pred.cpu() - fov_true).abs()

    stats = {"aug/fov_err_deg": fov_err.mean().item()}
    alpha_err = None
    if alpha is not None and "aug_alpha_true" in batch:
        alpha_true = batch["aug_alpha_true"].detach().float().flatten().cpu()
        alpha_err = (alpha.cpu() - alpha_true).abs()
        finite = torch.isfinite(alpha_err)
        if bool(finite.any()):
            stats["aug/alpha_err"] = alpha_err[finite].mean().item()

    if "aug_model" in batch:
        codes = batch["aug_model"].detach().flatten().cpu()
        for name, code in MODEL_CODES.items():
            picked = codes == code
            if not bool(picked.any()):
                continue
            stats[f"aug/fov_err_deg_{name}"] = fov_err[picked].mean().item()
            if alpha_err is not None:
                chosen = picked & torch.isfinite(alpha_err)
                if bool(chosen.any()):
                    stats[f"aug/alpha_err_{name}"] = alpha_err[chosen].mean().item()
    return stats


def render_grid(result: edict) -> np.ndarray:
    """First sample of the batch: target views on top, rendered views below, as HxWx3 uint8."""
    pred = result.render[0].detach().float().clamp(0.0, 1.0)
    target = result.target_image[0].detach().float().clamp(0.0, 1.0)
    if target.shape[-2:] != pred.shape[-2:]:
        target = F.interpolate(target, size=pred.shape[-2:], mode="bilinear", align_corners=False)
    rows = [torch.cat(list(views), dim=-1) for views in (target, pred)]
    grid = torch.cat(rows, dim=-2)
    return (grid.permute(1, 2, 0).cpu().numpy() * 255.0).round().astype(np.uint8)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", "-c", required=True)
    parser.add_argument("--set", "-s", action="append", nargs=2, default=[])
    args = parser.parse_args()

    config = load_config(args.config, args.set)
    device, rank, local_rank, world_size = setup_distributed()
    seed = int(config.training.get("seed", 777)) + rank  # training.seed, default 777 as before
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = bool(config.training.get("use_tf32", True))
    torch.backends.cudnn.allow_tf32 = bool(config.training.get("use_tf32", True))

    dataset, dataloader = build_dataloader(config, rank, world_size)
    if len(dataloader) == 0:
        raise RuntimeError(
            "Training dataloader is empty. Increase data_repeat or reduce "
            f"training.batch_size_per_gpu={config.training.batch_size_per_gpu} "
            f"for dataset length {len(dataset)} across world_size={world_size}."
        )
    model = build_model(config, device, rank)
    loss_modules = build_loss_modules(config, device)
    if world_size > 1:
        device_ids = [local_rank] if device.type == "cuda" else None
        model = DDP(model, device_ids=device_ids, find_unused_parameters=True)

    grad_accum = int(config.training.get("grad_accum_steps", 1))
    max_steps = int(config.training.max_fwdbwd_passes)
    job_overview = get_job_overview(
        num_gpus=world_size,
        num_epochs=int(config.training.get("num_epochs", 1000000)),
        num_train_samples=len(dataset),
        batch_size_per_gpu=int(config.training.batch_size_per_gpu),
        grad_accum_steps=grad_accum,
        max_fwdbwd_passes=max_steps,
    )
    optimizer = configure_optimizer(
        model,
        float(config.training.get("weight_decay", 0.05)),
        float(config.training.lr),
        (float(config.training.get("beta1", 0.9)), float(config.training.get("beta2", 0.95))),
    )
    camera_lr_scale = float(config.training.get("camera_lr_scale", 1.0))
    # training.camera_lr_decay_steps counts forward/backward passes like max_fwdbwd_passes, the
    # scheduler ticks once per accumulation cycle, so round up to cover the requested passes.
    camera_lr_decay_updates = fwdbwd_passes_to_param_updates(
        int(config.training.get("camera_lr_decay_steps", 0)), grad_accum
    )
    warmup_steps = int(config.training.get("warmup", 0))
    notice = camera_lr_notice(camera_lr_scale, camera_lr_decay_updates, warmup_steps)
    if notice is not None and is_rank0(rank):
        print(notice)
    # job_overview rounds up to whole epochs, so the decay normally ends above zero; with
    # training.anneal_to_max_steps it reaches zero exactly at max_fwdbwd_passes instead.
    schedule_updates = job_overview.num_param_updates
    if bool(config.training.get("anneal_to_max_steps", False)):
        schedule_updates = fwdbwd_passes_to_param_updates(max_steps, grad_accum)
    lr_scheduler = configure_lr_scheduler(
        optimizer,
        schedule_updates,
        warmup_steps,
        str(config.training.get("scheduler_type", "cosine")),
        camera_lr_scale=camera_lr_scale,
        camera_lr_decay_updates=camera_lr_decay_updates,
    )
    resume_ckpt = config.training.get("resume_ckpt")
    step = 0
    param_update_step = 0
    if (
        resume_ckpt
        and str(resume_ckpt).lower() != "none"
        and not bool(config.training.get("reset_training_state", False))
    ):
        checkpoint = torch.load(resume_ckpt, map_location="cpu")
        if "optimizer" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer"])
        if "lr_scheduler" in checkpoint:
            lr_scheduler.load_state_dict(checkpoint["lr_scheduler"])
        step = int(checkpoint.get("fwdbwd_pass_step", checkpoint.get("step", 0)))
        param_update_step = int(checkpoint.get("param_update_step", step))

    # training.ema_decay > 0 keeps an exponential moving average of the weights (rank 0 only),
    # stores it in every checkpoint and writes last_ema.pt with the averaged weights at the end.
    ema_decay = float(config.training.get("ema_decay", 0.0))
    ema = None
    ema_updates = 0
    if ema_decay > 0.0 and is_rank0(rank):
        module = model.module if isinstance(model, DDP) else model
        ema = {
            key: value.detach().float().clone()
            for key, value in module.state_dict().items()
            if value.dtype.is_floating_point
        }
        if (
            resume_ckpt
            and str(resume_ckpt).lower() != "none"
            and not bool(config.training.get("reset_training_state", False))
        ):
            saved = torch.load(resume_ckpt, map_location=device).get("ema")
            if saved is not None:
                ema = {key: saved[key].to(device).float() if key in saved else value for key, value in ema.items()}
                ema_updates = param_update_step

    scaler = torch.cuda.amp.GradScaler(
        enabled=bool(config.training.get("use_amp", True))
        and str(config.training.get("amp_dtype", "bf16")).lower() == "fp16"
    )
    amp_dtype = torch.bfloat16 if str(config.training.get("amp_dtype", "bf16")).lower() == "bf16" else torch.float16
    amp_enabled = bool(config.training.get("use_amp", True)) and device.type == "cuda"

    checkpoint_dir = os.path.abspath(config.training.checkpoint_dir)
    os.makedirs(checkpoint_dir, exist_ok=True)
    if is_rank0(rank):
        with open(os.path.join(checkpoint_dir, "config.yaml"), "w", encoding="utf-8") as handle:
            yaml.safe_dump(_to_plain(config), handle, sort_keys=False)
    model.train()
    optimizer.zero_grad(set_to_none=True)
    start_time = time.time()
    nonfinite_skips = 0
    wandb_run = init_wandb(config, rank)
    vis_every = int(config.training.get("vis_every", 500))

    while step < max_steps:
        if hasattr(dataset, "update_iteration"):
            dataset.update_iteration(step)
        dataloader = make_dataloader(dataset, config, rank, world_size)
        if len(dataloader) == 0:
            raise RuntimeError(
                "Training dataloader is empty after rebuild. Increase data_repeat or reduce "
                f"training.batch_size_per_gpu={config.training.batch_size_per_gpu}."
            )
        cur_epoch = step // len(dataloader)
        if hasattr(dataloader.sampler, "set_epoch"):
            dataloader.sampler.set_epoch(cur_epoch)
        epoch_step_limit = len(dataloader)
        if bool(config.training.view_selector.get("use_curriculum", False)):
            epoch_step_limit = min(epoch_step_limit, int(config.training.get("max_iter_epoch", 100)))

        epoch_steps = 0
        for batch in dataloader:
            batch = {
                key: value.to(device, non_blocking=True) if torch.is_tensor(value) else value
                for key, value in batch.items()
            }

            autocast_ctx = (
                torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled)
                if device.type == "cuda"
                else nullcontext()
            )
            should_update = (step + 1) % grad_accum == 0
            sync_ctx = (
                model.no_sync()
                if isinstance(model, DDP) and not should_update
                else nullcontext()
            )
            with sync_ctx:
                with autocast_ctx:
                    result = model(batch, iter=step)
                    metrics = compute_loss(result, batch, config, loss_modules, step=step)
                    loss = metrics.loss / grad_accum
                scaler.scale(loss).backward()

            if should_update:
                scaler.unscale_(optimizer)
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    float(config.training.get("grad_clip_norm", 1.0)),
                )
                allowed_gradnorm = float(config.training.get("grad_clip_norm", 1.0)) * float(
                    config.training.get("allowed_gradnorm_factor", 2.0)
                )
                no_pass_steps = int(config.training.get("no_pass_steps", 10))
                # A NaN norm compares False above the limit, so skip non-finite gradients explicitly.
                skip_optimizer_step = bool(not torch.isfinite(grad_norm) or (grad_norm > allowed_gradnorm and (step + 1) > no_pass_steps))
                nonfinite_skips = 0 if torch.isfinite(grad_norm) else nonfinite_skips + 1
                if nonfinite_skips >= 20:
                    raise RuntimeError(f"20 consecutive non-finite gradients at step {step + 1}")
                if skip_optimizer_step and is_rank0(rank):
                    print(
                        f"WARNING: step {step + 1} grad norm {float(grad_norm):.6f} "
                        f"(limit {allowed_gradnorm:.6f}), skipping optimizer step"
                    )
                if not skip_optimizer_step:
                    scaler.step(optimizer)
                    scaler.update()
                    param_update_step += 1
                    if ema is not None:
                        update_ema(model, ema, ema_decay, ema_updates)
                        ema_updates += 1
                lr_scheduler.step()
                optimizer.zero_grad(set_to_none=True)
            else:
                grad_norm = torch.tensor(float("nan"), device=device)

            step += 1
            epoch_steps += 1
            if is_rank0(rank) and (step == 1 or step % int(config.training.get("print_every", 20)) == 0):
                elapsed = time.time() - start_time
                camera_lr = next(
                    (
                        group["lr"]
                        for group in optimizer.param_groups
                        if str(group.get("name", "")).startswith("camera")
                    ),
                    optimizer.param_groups[0]["lr"],
                )
                print(
                    f"step {step}/{max_steps} "
                    f"param_update_step={param_update_step} "
                    f"loss={metrics.loss.item():.6f} "
                    f"mse={metrics.mse.item():.6f} "
                    f"l1={metrics.l1.item():.6f} "
                    f"perceptual={metrics.perceptual.item():.6f} "
                    f"psnr={metrics.psnr.item():.2f} "
                    f"lr={optimizer.param_groups[0]['lr']:.8f} "
                    f"camera_lr={camera_lr:.8f} "
                    f"grad_norm={float(grad_norm):.3f} "
                    + "".join(f"{k}={float(v):.4g} " for k, v in metrics.items() if k.startswith("epi_"))
                    + f"time={elapsed:.1f}s"
                )
                if wandb_run is not None:
                    log_data = {
                        "train/loss": metrics.loss.item(),
                        "train/mse": metrics.mse.item(),
                        "train/l1": metrics.l1.item(),
                        "train/perceptual": metrics.perceptual.item(),
                        "train/psnr": metrics.psnr.item(),
                        "train/lr": optimizer.param_groups[0]["lr"],
                        "train/camera_lr": camera_lr,
                        "train/grad_norm": float(grad_norm),
                        "train/param_update_step": param_update_step,
                        "train/mask_fraction": metrics.mask_fraction.item(),
                        # The residual itself and what it contributes to the loss. Both are a
                        # constant zero while training.line_loss_weight is zero.
                        "train/line_residual": metrics.line_residual.item(),
                        "train/line_loss": float(config.training.get("line_loss_weight", 0.0))
                        * metrics.line_residual.item(),
                        **{f"train/{k}": float(v) for k, v in metrics.items() if k.startswith("epi_")},
                        **camera_stats(result, config.model.get("camera_model", "pinhole")),
                        **aug_stats(result, batch, config.model.get("camera_model", "pinhole")),
                    }
                    wandb_run.log(log_data, step=step)

            if wandb_run is not None and vis_every > 0 and (step == 1 or step % vis_every == 0):
                import wandb

                wandb_run.log(
                    {"render/target_top_pred_bottom": wandb.Image(render_grid(result), caption=f"step {step}")},
                    step=step,
                )

            if is_rank0(rank) and step % int(config.training.get("checkpoint_every", 2000)) == 0:
                save_checkpoint(
                    os.path.join(checkpoint_dir, f"ckpt_{step:016d}.pt"),
                    model,
                    optimizer,
                    lr_scheduler,
                    step,
                    param_update_step,
                    config,
                    ema,
                )

            if step >= max_steps or epoch_steps >= epoch_step_limit:
                break

    if is_rank0(rank) and bool(config.training.get("save_last", True)):
        save_checkpoint(
            os.path.join(checkpoint_dir, "last.pt"),
            model,
            optimizer,
            lr_scheduler,
            step,
            param_update_step,
            config,
            ema,
        )
        if ema is not None:
            torch.save(
                {"model": ema_model_state(model, ema), "step": step, "config": _to_plain(config)},
                os.path.join(checkpoint_dir, "last_ema.pt"),
            )
    if wandb_run is not None:
        wandb_run.finish()
    cleanup_distributed()


if __name__ == "__main__":
    main()
