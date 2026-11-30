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
from training.correspondence_geometry import DEFAULT_TRIM, epipolar_residual_mean
from training.datasets import build_dataset as build_config_dataset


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
    """Forward/backward passes, the unit of max_fwdbwd_passes, into the parameter updates the scheduler counts."""
    fwdbwd_passes = max(0, int(fwdbwd_passes))
    grad_accum_steps = max(1, int(grad_accum_steps))
    return -(-fwdbwd_passes // grad_accum_steps)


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
    from 1 to 0 over camera_lr_decay_updates parameter updates and exactly 0 afterwards. The focal
    length and the UCM alpha reach their correct value early and drift away over the rest of a long
    run, so freezing them after the healthy phase keeps them there. camera_lr_decay_updates is counted
    in parameter updates, the unit the scheduler ticks in, not in forward/backward passes.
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


def correspondence_loss(result: edict, config: edict) -> Optional[torch.Tensor]:
    """The epipolar residual of the input view correspondences under the PREDICTED camera, or None.

    Two pixels that image the same 3D point give two viewing rays that have to meet, so those rays
    and the baseline between the two projection centres are coplanar, and with the poses held fixed
    whether they are is decided by the intrinsics alone (`training/correspondence_geometry.py`
    derives it). So this term scores the predicted focal length, principal point, alpha and beta
    against the matches the loader carries, with no ground truth camera and no reprojection
    anywhere, and its gradient reaches the camera heads directly rather than through the rendering.

    It exists next to `plumbline_loss` because that one has a hole this one fills: under a pinhole
    camera a straight 3D line images straight at every focal length, so the plumb line residual is
    identically zero in f and teaches nothing, which is exactly where the narrow cameras of the
    benchmark live. The epipolar residual does depend on f for a general motion between the two
    views; see the module docstring for the two motions where it does not.

    Returns None, and costs nothing at all, unless `training.match_loss_weight` is positive AND the
    batch carried matches; then the caller adds weight * residual to the loss.

    What the term reads
    -------------------
    * `result.input_match_pixels` [b, p, n_max, 4], p view pairs with up to n_max matches each, the
      columns being x_A, y_A, x_B, y_B in the pixel convention of the INPUT images. Unused rows are
      `correspondence_geometry.PAD_VALUE`.
    * `result.input_match_views` [b, p, 2] long, which two views each pair connects. The indices run
      over the INPUT view axis, that is they are already mapped through the model's `input_idx`, the
      same way `fxfycxcy_input` is. A gather that forgets that mapping is the classic way to build a
      loss that looks plausible and teaches nothing, so the indices are range checked here.
    * `result.input_match_weights` [b, p, n_max], optional, the matcher's confidence.
    * `result.fxfycxcy_input` [b, v_input, d], before any detach, normalised by the image size
      exactly as `cam_info_to_plucker` receives them, and PER VIEW on this branch.
    * `result.c2w_input` [b, v_input, 4, 4], the predicted poses, detached by default.

    The pose is detached, and that is a choice, not an oversight
    ------------------------------------------------------------
    The residual can be lowered two ways: by fixing the rays, which is the camera and the point of
    the term, or by bending the pose until the wrong rays happen to be coplanar, which is cheaper
    and teaches the model nothing about its camera. Detaching R and t leaves only the first route
    open. `training.match_loss_detach_pose` switches it off so the other variant is measurable as a
    sieve arm, and it defaults to detached.

    Autocast has to be switched OFF, not just cast away
    ---------------------------------------------------
    `compute_loss` runs inside the training step's `torch.autocast`, and autocast is not a property
    of the tensors, it is a property of the operation: it re-casts the inputs of every matmul and
    einsum it sees back to bf16, so calling `.float()` on the arguments achieves nothing at all.
    The residual is a triple product of three nearly coplanar unit vectors, a small difference of
    large nearly equal numbers, and the rotation of each ray into the world frame is an einsum.
    Measured on 72 synthetic correspondences over three view pairs of 256 pixel images, cpu:

        residual at the camera that produced them    float32 6.7e-9    bf16 autocast 3.0e-4
        focal length gradient at f times 0.99        float32 -1.06e-2  bf16 autocast +1.58e-3
        focal length gradient at f times 1.25        float32 +5.85e-3  bf16 autocast +6.14e-3

    Read the three rows in order. The noise floor is forty thousand times the float32 value, and in
    absolute terms it is a fifth of the whole residual at f times 1.05, so a camera that is already
    within a few percent of the truth would be scored against noise rather than against geometry.
    The second row is what that costs: at f times 0.99 the gradient does not merely get noisy, it
    CHANGES SIGN and pushes the focal length further away from the truth. On cuda the same point
    keeps its sign but comes out at -4.1e-3, sixty percent off. Far from the truth, third row, the
    signal is large enough to survive, which is exactly why this cannot be caught by watching a
    training curve: the term would look like it works and then fight the model near convergence. So
    the whole evaluation runs inside an explicit `torch.autocast(..., enabled=False)` block, and
    `tests/test_correspondence_loss.py` pins it.

    That guard covers the forward only. Autograd replays the recorded nodes under whatever autocast
    context is active when `backward` is called, so a backward taken INSIDE an autocast block can
    run these einsums in bf16 after all. For THIS term that turned out to be harmless, the gradient
    moving by at most one percent on either device, where for the plumb line residual it flipped the
    sign on the cpu. `main` takes its backward outside the `with autocast_ctx` block either way and
    a test pins that placement, because it is the same block the line term depends on and a refactor
    that moved it would be silent here and loud there.

    Trimmed per sample, not per batch
    ---------------------------------
    `epipolar_residual_mean` trims the worst matches over all its leading dimensions at once, which
    across a batch means the worst matches of the WORST sample go first. That is backwards: the
    sample whose predicted camera is furthest off is the one whose matches score highest, so a
    global trim silences precisely the gradient the term exists to deliver. Each sample is therefore
    trimmed and averaged on its own and the scalars are averaged afterwards, which leaves every
    sample with the same weight whatever its camera is doing. Within one sample the trim still does
    its job of dropping the matches the matcher got wrong.
    """
    weight = float(config.training.get("match_loss_weight", 0.0))
    if weight <= 0.0 or "input_match_pixels" not in result:
        return None
    matches = result.input_match_pixels                             # [b, p, n_max, 4]
    views = result.input_match_views                                # [b, p, 2], long
    intrinsics = result.fxfycxcy_input                              # [b, v_input, d]
    poses = result.c2w_input                                        # [b, v_input, 4, 4]
    match_weights = result.get("input_match_weights")               # [b, p, n_max] or None
    h, w = result.image.shape[-2:]
    camera_model = config.model.get("camera_model", "pinhole")
    trim = float(config.training.get("match_loss_trim", DEFAULT_TRIM))

    v_input = intrinsics.shape[1]
    if views.shape[-1] != 2 or views.shape[:2] != matches.shape[:2]:
        raise ValueError(
            f"input_match_views {tuple(views.shape)} does not pair up with "
            f"input_match_pixels {tuple(matches.shape)}"
        )
    if views.numel() and (int(views.min()) < 0 or int(views.max()) >= v_input):
        raise ValueError(
            f"input_match_views point outside the {v_input} input views; they have to be indices "
            "into the input view axis, mapped through input_idx like fxfycxcy_input is"
        )
    if bool(config.training.get("match_loss_detach_pose", True)):
        poses = poses.detach()

    with torch.autocast(device_type=matches.device.type, enabled=False):
        matches = matches.float()
        intrinsics = intrinsics.float()
        poses = poses.float()
        per_sample = []
        for i in range(matches.shape[0]):
            index_a, index_b = views[i, :, 0], views[i, :, 1]        # [p] each
            per_sample.append(
                epipolar_residual_mean(
                    intrinsics[i][index_a][:, None, :],              # [p, 1, d], one per pair
                    intrinsics[i][index_b][:, None, :],
                    camera_model,
                    matches[i],                                      # [p, n_max, 4]
                    poses[i][index_a][:, None],                      # [p, 1, 4, 4]
                    poses[i][index_b][:, None],
                    (int(h), int(w)),
                    normalized_intrinsics=True,
                    trim=trim,
                    weights=None if match_weights is None else match_weights[i].float(),
                )
            )
        return torch.stack(per_sample).mean()


def compute_loss(result: edict, batch: Dict[str, torch.Tensor], config: edict, loss_modules: edict) -> edict:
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
    # Off by default, and then not even added: with match_loss_weight at 0 the loss tensor is the
    # very same one the run produced before this term existed, down to the last bit.
    residual = correspondence_loss(result, config)
    match_residual = pred.new_tensor(0.0) if residual is None else residual.detach().to(pred.dtype)
    if residual is not None:
        loss = loss + float(config.training.match_loss_weight) * residual
    psnr = -10.0 * torch.log10(mse.clamp_min(1e-8))
    return edict(
        loss=loss,
        mse=mse.detach(),
        l1=l1.detach(),
        perceptual=perceptual.detach(),
        psnr=psnr.detach(),
        mask_fraction=pred.new_tensor(inside),
        match_residual=match_residual,
    )


def save_checkpoint(
    path: str,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    lr_scheduler: torch.optim.lr_scheduler.LambdaLR,
    fwdbwd_pass_step: int,
    param_update_step: int,
    config: edict,
) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    module = model.module if isinstance(model, DDP) else model
    torch.save(
        {
            "model": module.state_dict(),
            "optimizer": optimizer.state_dict(),
            "lr_scheduler": lr_scheduler.state_dict(),
            "step": fwdbwd_pass_step,
            "fwdbwd_pass_step": fwdbwd_pass_step,
            "param_update_step": param_update_step,
            "config": _to_plain(config),
        },
        path,
    )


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


def view_spread(values: torch.Tensor, num_scenes: int) -> Optional[float]:
    """How far the views of one scene disagree, averaged over the scenes.

    `values` is one number per view, [num_scenes * v] in the order the model returns them. The
    spread is the standard deviation over the views of a scene, so it is zero exactly when every
    view of a scene got the same camera. None when the shape does not split into whole scenes or a
    scene has fewer than two views, because there is nothing to compare then.
    """
    total = values.numel()
    if num_scenes < 1 or total % num_scenes != 0 or total // num_scenes < 2:
        return None
    spread = values.reshape(num_scenes, -1).std(dim=1).mean().item()
    return spread if math.isfinite(spread) else None


def camera_stats(result: edict, camera_model: str) -> Dict[str, float]:
    """Mean predicted focal length (normalized by image width) and the FOV across the image width.

    Every mean comes with the spread over the views of a scene, the `_spread` keys, because the mean
    alone
    cannot say whether the per view camera head separates the views at all: a head that predicts one
    camera for the whole scene and a head that predicts a different one per view can produce the
    same average. The spread needs to know how many scenes there are, which `result.c2w` carries as
    its batch dimension; without it only the means are logged.
    """
    fx = result.fxfycxcy[:, 0].detach().float()
    alpha = result.fxfycxcy[:, 4].detach().float() if camera_model in UCM_MODELS else None
    beta = result.fxfycxcy[:, 5].detach().float() if camera_model == "eucm" else None
    fov = 2.0 * camera_theta(0.5 / fx.clamp_min(1e-6), camera_model, alpha, beta)
    stats = {"camera/fx_norm": fx.mean().item(), "camera/fov_deg": math.degrees(fov.mean().item())}
    if alpha is not None:
        stats["camera/alpha"] = alpha.mean().item()
    if beta is not None:
        stats["camera/beta"] = beta.mean().item()

    c2w = result.get("c2w", None)
    if c2w is None:
        return stats
    num_scenes = int(c2w.shape[0])
    for key, values in (
        ("camera/fx_norm", fx),
        ("camera/fov_deg", torch.rad2deg(fov)),
        ("camera/alpha", alpha),
        ("camera/beta", beta),
    ):
        if values is None or key not in stats:
            continue
        spread = view_spread(values, num_scenes)
        if spread is not None:
            stats[f"{key}_spread"] = spread
    return stats


def aug_stats(
    result: edict, batch: Dict[str, torch.Tensor], camera_model: str
) -> Dict[str, float]:
    """How far the predicted camera is from the one the augmentation actually drew.

    Empty unless the batch carries `aug_fov_true`, so a run without camera augmentation logs exactly
    what it logged before. The true values are never fed to the model, they only score it here.
    The errors are reported overall and per drawn model, because a pinhole and a 195 degree fisheye
    are very different jobs and a single mean would hide which one fails.

    Both readings are always logged, under keys that say which one they are, and that matters more
    than it looks. `aug/fov_err_deg` averages the predicted focal length over the views of a sample
    before scoring it once, and `aug/fov_err_deg_per_view` scores every view against its own camera.
    The two are not the same number even when every view really does share one camera, because
    averaging the prediction first cancels the scatter between the views: three percent of scatter
    reads as 0.7 degrees averaged and as 2.6 degrees per view. If the shape of the true fields alone
    decided which reduction is logged, a run at `camera_aug_per_view_fraction` zero and a run above
    it would write different quantities under one name, and comparing them would measure the
    reduction instead of the model. Hence both, always, whatever shape the truth arrives in.

    The true fields come in two shapes, see `TartanAirDataset._aug_truth`: one value per sample as
    long as every view of a sample shares a camera, one value per view once the loader draws a camera
    per view. A scalar field stands for all views of its sample, so both readings are defined either
    way; the per view reading of a one camera sample simply scores every view against the one camera
    the whole sample got.

    The per sample reading counts only the samples whose views really do share one camera, for the
    reason written out where `shared` is built. The per view reading counts every sample.
    """
    if "aug_fov_true" not in batch:
        return {}

    # Everything is compared on the CPU: the batch fields arrive on the training device, the stats
    # end up as Python floats anyway, and a few scalars per batch cost nothing.
    truth = batch["aug_fov_true"].detach()
    per_view = truth.dim() > 1                                                  # [b, v] instead of [b]
    b = int(truth.shape[0])
    # [b*v_all, 4, 5 or 6] back to [b, v_all, .].
    fxfycxcy = result.fxfycxcy.detach().float().reshape(b, -1, result.fxfycxcy.shape[-1])
    # `forward` pads a sample of fewer than ten views by repeating the last one, and a padded view
    # carries no camera of its own, so every reading stops at the views the loader really drew for.
    # The images say how many that are, whatever shape the true fields have.
    views = int(fxfycxcy.shape[1])
    if per_view:
        views = min(views, int(truth.shape[1]))
    images = batch.get("image")
    if images is not None and images.dim() >= 2:
        views = min(views, int(images.shape[1]))
    fxfycxcy = fxfycxcy[:, :views]

    def spread_over_views(name: str) -> torch.Tensor:
        """[b, v] of a drawn value, a scalar field repeated over the views of its sample."""
        value = batch[name].detach().cpu()
        return value[:, :views] if per_view else value.reshape(b, 1).expand(b, views)

    def one_per_sample(name: str) -> torch.Tensor:
        """[b] of a drawn value. A scalar field is passed through untouched, so a run without per
        view cameras reports exactly the number it reported before they existed."""
        value = batch[name].detach().cpu()
        return value[:, :views].float().mean(dim=1) if per_view else value.reshape(-1)

    usable = fxfycxcy.shape[-1] >= {"ucm": 5, "eucm": 6}.get(camera_model, 4)
    # Without its extra intrinsics there is no (E)UCM camera to speak of, so the FOV falls back to the
    # pinhole one instead of asking camera_theta for an alpha and a beta that are not in the vector.
    model_for_fov = camera_model if usable else "pinhole"

    def errors(fx, alpha, beta, fov_true, alpha_true, codes, suffix):
        """One block of statistics from flat tensors of matching length."""
        fov_pred = torch.rad2deg(2.0 * camera_theta(0.5 / fx.clamp_min(1e-6), model_for_fov, alpha, beta))
        fov_err = (fov_pred.cpu() - fov_true.float()).abs()
        block = {f"aug/fov_err_deg{suffix}": fov_err.mean().item()}
        alpha_err = None
        if alpha is not None and alpha_true is not None:
            alpha_err = (alpha.cpu() - alpha_true.float()).abs()
            finite = torch.isfinite(alpha_err)
            if bool(finite.any()):
                block[f"aug/alpha_err{suffix}"] = alpha_err[finite].mean().item()
        if codes is None:
            return block
        # The errors are reported per drawn model as well, because a pinhole and a 195 degree
        # fisheye are very different jobs and a single mean would hide which one fails.
        for name, code in MODEL_CODES.items():
            picked = codes == code
            if not bool(picked.any()):
                continue
            block[f"aug/fov_err_deg{suffix}_{name}"] = fov_err[picked].mean().item()
            if alpha_err is not None:
                chosen = picked & torch.isfinite(alpha_err)
                if bool(chosen.any()):
                    block[f"aug/alpha_err{suffix}_{name}"] = alpha_err[chosen].mean().item()
        return block

    def column(index):
        return fxfycxcy[..., index] if usable and index < fxfycxcy.shape[-1] else None

    alpha_column = column(4) if camera_model in UCM_MODELS else None
    beta_column = column(5) if camera_model == "eucm" else None
    has_alpha_true = "aug_alpha_true" in batch
    codes_per_view = spread_over_views("aug_model") if "aug_model" in batch else None

    # One reading per sample, the views averaged first, which is what this always reported. It is
    # only defined for a sample whose views share one camera. Averaging the focal length of several
    # cameras and comparing the field of view of that average against the average field of view
    # measures the curvature of the projection, not the model: the mapping from focal length to
    # field of view is not linear, so a perfect prediction scores several degrees instead of zero,
    # and that is a bias, not noise, so it does not average away over the steps of a run. alpha
    # happens to survive the same reduction because it enters it linearly, which is why only the
    # field of view key showed it. A sample whose views were drawn from different cameras is
    # therefore left out of this reading entirely, including its per model split; the per view
    # reading below keeps it. A batch without a single one camera sample reports no per sample key
    # at all, which is fewer points in the log rather than wrong ones.
    shared = torch.ones(b, dtype=torch.bool)
    for name in ("aug_fov_true", "aug_alpha_true", "aug_model"):
        if name in batch:
            field = spread_over_views(name)
            shared &= (field == field[:, :1]).all(dim=1)
    stats = {}
    if bool(shared.any()):
        keep = shared.to(fxfycxcy.device)
        one_camera = fxfycxcy[keep]
        stats = errors(
            one_camera[..., 0].mean(dim=1),
            None if alpha_column is None else one_camera[..., 4].mean(dim=1),
            None if beta_column is None else one_camera[..., 5].mean(dim=1),
            one_per_sample("aug_fov_true")[shared],
            one_per_sample("aug_alpha_true")[shared] if has_alpha_true else None,
            None if codes_per_view is None else codes_per_view[shared][:, 0],
            "",
        )
    # And one reading per view, every view against the camera it was drawn for.
    stats.update(errors(
        fxfycxcy[..., 0].reshape(-1),
        None if alpha_column is None else alpha_column.reshape(-1),
        None if beta_column is None else beta_column.reshape(-1),
        spread_over_views("aug_fov_true").reshape(-1),
        spread_over_views("aug_alpha_true").reshape(-1) if has_alpha_true else None,
        None if codes_per_view is None else codes_per_view.reshape(-1),
        "_per_view",
    ))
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
    random.seed(777 + rank)
    np.random.seed(777 + rank)
    torch.manual_seed(777 + rank)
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
    lr_scheduler = configure_lr_scheduler(
        optimizer,
        job_overview.num_param_updates,
        int(config.training.get("warmup", 0)),
        str(config.training.get("scheduler_type", "cosine")),
        camera_lr_scale=float(config.training.get("camera_lr_scale", 1.0)),
        # training.camera_lr_decay_steps counts forward/backward passes like max_fwdbwd_passes, the
        # scheduler ticks once per parameter update, so round up to cover the requested passes.
        camera_lr_decay_updates=fwdbwd_passes_to_param_updates(
            int(config.training.get("camera_lr_decay_steps", 0)), grad_accum
        ),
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
                    metrics = compute_loss(result, batch, config, loss_modules)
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
                    f"time={elapsed:.1f}s"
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
                        "train/match_residual": metrics.match_residual.item(),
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
        )
    if wandb_run is not None:
        wandb_run.finish()
    cleanup_distributed()


if __name__ == "__main__":
    main()
