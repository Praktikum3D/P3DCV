from __future__ import annotations

import argparse
import importlib
import inspect
import math
import os
import random
import time
import uuid  # [P3DCV-WANDB]
from contextlib import nullcontext
from typing import Any, Dict, Iterable, Tuple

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
from training.datasets import build_dataset as build_config_dataset
from training.datasets import build_validation_datasets  # [P3DCV-CURRICULUM]
from training.validation import format_validation, run_validation  # [P3DCV-CURRICULUM]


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
        # [P3DCV-KB] warm start of the KB camera head from the pinhole head, only
        # when the checkpoint has no KB head (resuming a kb run keeps its head)
        pose_predictor = getattr(model, "pose_predictor", None)
        if getattr(pose_predictor, "camera_model", "pinhole") == "kb":
            if any(key.startswith("pose_predictor.kb_head.") for key in missing):
                pose_predictor.init_kb_head_from_pinhole()
                if is_rank0(rank):
                    print("[P3DCV-KB] KB camera head initialised from the pinhole head and the prior camera")
    apply_freeze(model, config, rank)  # [P3DCV-FREEZE]
    return model


def apply_freeze(model: torch.nn.Module, config: edict, rank: int = 0) -> None:
    """[P3DCV-FREEZE] training.freeze: {enabled: true, trainable: [prefix, ...]}.
    Every parameter whose name does not start with one of the prefixes gets
    requires_grad=False, so the optimizer (built from requires_grad parameters)
    never sees it. Gradients still flow THROUGH frozen layers to the trainable
    ones, e.g. from the render through the frozen geometry encoder to the
    camera head. A prefix matches a whole name component ("mlp_fuse" matches
    "mlp_fuse.1.weight", not "mlp_fuse2.weight")."""
    freeze = config.training.get("freeze", None) or {}
    if not bool(freeze.get("enabled", False)):
        return
    trainable = freeze.get("trainable", None) or []
    if isinstance(trainable, str):  # from the command line: -s training.freeze.trainable a,b
        trainable = trainable.strip("[]").split(",")
    prefixes = [str(p).strip().rstrip(".") for p in trainable if str(p).strip()]
    names = [name for name, _ in model.named_parameters()]
    unknown = [p for p in prefixes if not any(n == p or n.startswith(p + ".") for n in names)]
    if unknown:
        raise ValueError(f"training.freeze.trainable: no parameter starts with {unknown}")
    counts = {"trainable": 0, "frozen": 0}
    per_prefix = {p: 0 for p in prefixes}
    for name, param in model.named_parameters():
        match = next((p for p in prefixes if name == p or name.startswith(p + ".")), None)
        param.requires_grad_(match is not None)
        counts["trainable" if match else "frozen"] += param.numel()
        if match:
            per_prefix[match] += param.numel()
    if is_rank0(rank):
        total = counts["trainable"] + counts["frozen"]
        print(
            f"[P3DCV-FREEZE] trainable {counts['trainable'] / 1e6:.2f}M of {total / 1e6:.1f}M parameters "
            f"({100.0 * counts['trainable'] / max(total, 1):.1f}%): "
            + ", ".join(f"{p}={n / 1e6:.2f}M" for p, n in per_prefix.items())
        )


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


def configure_optimizer(
    model: torch.nn.Module,
    weight_decay: float,
    learning_rate: float,
    betas: tuple[float, float],
    camera_lr_mult: float = 1.0,
) -> torch.optim.Optimizer:
    param_dict = {name: param for name, param in model.named_parameters() if param.requires_grad}
    # [P3DCV-KB] the KB camera head can get its own learning rate
    # (training.camera_lr_mult x lr). Its parameters go into separate groups;
    # with the default 1.0 they stay in the usual groups.
    camera_names = set()
    if camera_lr_mult != 1.0:
        camera_names = {name for name in param_dict if ".kb_head." in f".{name}"}
    decay_params = [p for n, p in param_dict.items() if p.dim() >= 2 and n not in camera_names]
    nodecay_params = [p for n, p in param_dict.items() if p.dim() < 2 and n not in camera_names]
    optim_groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": nodecay_params, "weight_decay": 0.0},
    ]
    if camera_names:
        optim_groups += [
            {"params": [param_dict[n] for n in sorted(camera_names) if param_dict[n].dim() >= 2],
             "weight_decay": weight_decay, "lr": learning_rate * camera_lr_mult},
            {"params": [param_dict[n] for n in sorted(camera_names) if param_dict[n].dim() < 2],
             "weight_decay": 0.0, "lr": learning_rate * camera_lr_mult},
        ]
        print(f"[P3DCV-KB] camera head: {len(camera_names)} tensors at lr x {camera_lr_mult}")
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


def configure_lr_scheduler(
    optimizer: torch.optim.Optimizer,
    total_train_steps: int,
    warmup_steps: int,
    scheduler_type: str = "cosine",
) -> torch.optim.lr_scheduler.LambdaLR:
    total_train_steps = max(1, int(total_train_steps))
    warmup_steps = max(0, int(warmup_steps))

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

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def build_loss_modules(config: edict, device: torch.device) -> edict:
    modules = edict()
    if float(config.training.get("perceptual_loss_weight", 0.0)) > 0.0:
        modules.perceptual = PerceptualLoss(
            weight_path=config.training.get("perceptual_loss_weight_path")
        ).to(device)
    return modules


def compute_loss(
    result: edict, batch: Dict[str, torch.Tensor], config: edict, loss_modules: edict, step: int = 0
) -> edict:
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

    mask = result.get("target_mask")  # [b, v, 1, h, w] bool (True = valid) or None
    if mask is None:
        mse = F.mse_loss(pred, target)
        l1 = F.l1_loss(pred, target)
    else:
        # Ignore the empty black border of the targets (see utils/image_mask.py):
        # averages over valid pixels only, and the perceptual loss sees the
        # target in the invalid region, so neither pushes the render towards black.
        if mask.shape[-2:] != pred.shape[-2:]:
            b, v = mask.shape[:2]
            mask = F.interpolate(
                mask.reshape(b * v, 1, *mask.shape[-2:]).float(), size=pred.shape[-2:], mode="nearest"
            ).reshape(b, v, 1, *pred.shape[-2:]) > 0.5
        m = mask.to(pred.dtype)
        count = (m.sum() * pred.shape[2]).clamp_min(1.0)
        mse = ((pred - target).pow(2) * m).sum() / count
        l1 = ((pred - target).abs() * m).sum() / count
        pred = torch.where(mask, pred, target)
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
    psnr = -10.0 * torch.log10(mse.clamp_min(1e-8))
    metrics = edict(
        loss=loss,
        mse=mse.detach(),
        l1=l1.detach(),
        perceptual=perceptual.detach(),
        psnr=psnr.detach(),
    )
    # [P3DCV-KB] regularisers of the predicted KB camera (kb mode only):
    # monotone psi up to the image corner, and k~ towards the prior with a
    # weight that decays linearly from prior_weight_start to prior_weight_end.
    camera_reg = result.get("camera_reg")
    if camera_reg is not None:
        reg_cfg = config.training.get("camera_reg", None) or {}
        start = float(reg_cfg.get("prior_weight_start", 1.0e-2))
        end = float(reg_cfg.get("prior_weight_end", 1.0e-4))
        decay = max(1, int(reg_cfg.get("prior_decay_steps", 15000)))
        frac = min(max(float(step) / decay, 0.0), 1.0)
        prior_weight = start + (end - start) * frac
        mono_weight = float(reg_cfg.get("mono_weight", 1.0))
        metrics.loss = metrics.loss + mono_weight * camera_reg.monotone + prior_weight * camera_reg.prior
        metrics.cam_mono = camera_reg.monotone.detach()
        metrics.cam_prior = camera_reg.prior.detach()
        metrics.cam_prior_weight = prior_weight
    return metrics


def format_camera_log(result: edict, batch: Dict[str, torch.Tensor], metrics: edict) -> str:
    """[P3DCV-KB] Log line of the predicted KB camera: mean theta_e (degrees),
    f (pixels), k~1..k~4, the regularisers, and the same means per camera_family."""
    width = batch["image"].shape[-1]

    def summary(sel):
        theta = math.degrees(float(result.theta_e[sel].float().mean()))
        f_px = float(result.camera_f[sel].float().mean()) * width
        kt = result.k_tilde[sel].float().mean(dim=0).tolist()
        return f"theta_e={theta:.2f}deg f={f_px:.1f}px k~=[" + ", ".join(f"{x:+.4f}" for x in kt) + "]"

    everything = torch.ones_like(result.theta_e, dtype=torch.bool)
    line = (
        f"camera: {summary(everything)} "
        f"cam_mono={float(metrics.cam_mono):.6f} cam_prior={float(metrics.cam_prior):.6f}"
    )
    family = batch.get("camera_family")
    if torch.is_tensor(family):
        family = family.reshape(family.shape[0], -1)[:, 0].to(result.theta_e.device)
        for fam in sorted(set(family.tolist())):
            name = {0: "pinhole", 1: "kb"}.get(int(fam), str(fam))
            line += f" | {name}: {summary(family == fam)}"
    return line


# ---------------------------------------------------------------- [P3DCV-WANDB]
# Optional Weights & Biases logging, rank 0 only. Config block:
#   training.wandb: {enabled, project, entity, run_name, image_every, tags, mode}
# The API key is never read from the config: wandb takes it from the
# WANDB_API_KEY environment variable (set by slurm/train_overfit.sh from
# ~/.config/wandb/api_key). Without a key, or if wandb is missing, training
# goes on with a warning. WANDB_MODE=disabled / offline also work.


def init_wandb(config: edict, checkpoint_dir: str, rank: int):
    cfg = config.training.get("wandb", None) or {}
    if not is_rank0(rank) or not bool(cfg.get("enabled", False)):
        return None
    try:
        import wandb
    except ImportError:
        print("WARNING: training.wandb.enabled but wandb is not installed, not logging")
        return None
    mode = cfg.get("mode") or os.environ.get("WANDB_MODE") or "online"
    if mode == "online" and not os.environ.get("WANDB_API_KEY") and not os.path.exists(
        os.path.expanduser("~/.netrc")
    ):
        print("WARNING: no WANDB_API_KEY found, W&B logs offline into the checkpoint folder")
        mode = "offline"
    # Resume the same W&B run when the job continues in the same checkpoint folder.
    id_file = os.path.join(checkpoint_dir, "wandb_run_id.txt")
    if os.path.exists(id_file):
        with open(id_file, "r", encoding="utf-8") as handle:
            run_id = handle.read().strip()
    else:
        run_id = uuid.uuid4().hex[:8]
        with open(id_file, "w", encoding="utf-8") as handle:
            handle.write(run_id)
    try:
        run = wandb.init(
            project=cfg.get("project") or os.environ.get("WANDB_PROJECT") or "p3dcv-erayzer",
            entity=cfg.get("entity") or os.environ.get("WANDB_ENTITY") or None,
            name=cfg.get("run_name") or os.path.basename(os.path.normpath(checkpoint_dir)),
            id=run_id,
            resume="allow",
            dir=checkpoint_dir,
            mode=mode,
            tags=list(cfg.get("tags", []) or []),
            config=_to_plain(config),
            settings=_wandb_settings(wandb, cfg),
        )
    except Exception as exc:  # never kill a training job because of logging
        print(f"WARNING: wandb.init failed ({exc}), not logging")
        return None
    print(f"W&B run: {getattr(run, 'url', None) or run_id} (mode={mode})")
    return run


# [P3DCV-WANDB] Only these charts are sent to W&B unless training.wandb.verbose is
# true. "{level}" matches any validation level (and level/source) name.
WANDB_KEEP = {
    "train/loss", "train/psnr", "train/lr", "train/grad_norm",
    "train/curriculum_stage", "train/view_angle_max_deg",
    "camera/theta_e_deg", "camera/theta_e_gt_deg", "camera/theta_e_abs_err_deg",
    "images/target_top_render_bottom_bright",
}
WANDB_KEEP_VAL = {"psnr", "ssim", "RPA@15", "fov_err_deg"}


def wandb_filter(log: Dict[str, Any], config: edict) -> Dict[str, Any]:
    """[P3DCV-WANDB] Keep the important charts only (see WANDB_KEEP)."""
    if bool((config.training.get("wandb", None) or {}).get("verbose", False)):
        return log
    out = {}
    for key, value in log.items():
        if key in WANDB_KEEP or key.startswith("val_images/") or key.startswith("val/best_"):
            out[key] = value
        elif key.startswith("val/") and key.rsplit("/", 1)[-1] in WANDB_KEEP_VAL:
            out[key] = value
    return out


def _wandb_settings(wandb, cfg):
    """[P3DCV-WANDB] No GPU/CPU/disk/network charts and no machine metadata unless
    training.wandb.system_metrics is true (the setting name changed across versions)."""
    if bool(cfg.get("system_metrics", False)):
        return None
    for kwargs in ({"x_disable_stats": True, "x_disable_meta": True}, {"_disable_stats": True, "_disable_meta": True}):
        try:
            return wandb.Settings(**kwargs)
        except Exception:
            continue
    return None


def _to_uint8_image(chw: torch.Tensor):
    """[3, h, w] float in [0, 1] -> [h, w, 3] uint8. wandb.Image only casts float
    arrays to uint8 (no x255), so floats in [0, 1] would come out black."""
    return (chw.clamp(0, 1) * 255.0).round().to(torch.uint8).permute(1, 2, 0).numpy()


def _gt_theta_e(batch: Dict[str, torch.Tensor]):
    """Ground-truth theta_e (radians) per sample from the dataset's fxfycxcy and
    camera_family: equidistant fisheye psi = theta -> 0.5 / fx; pinhole
    psi = tan(theta) -> atan(0.5 / fx). fx is normalised by the width."""
    fxfycxcy, family = batch.get("fxfycxcy"), batch.get("camera_family")
    if not torch.is_tensor(fxfycxcy) or not torch.is_tensor(family):
        return None
    fx = fxfycxcy[:, 0, 0].float()
    family = family.reshape(family.shape[0], -1)[:, 0].to(fx.device)
    return torch.where(family == 1, 0.5 / fx, torch.atan(0.5 / fx))


def wandb_log_step(
    run, step: int, metrics: edict, result: edict, batch: Dict[str, torch.Tensor], lr: float,
    grad_norm: float, param_update_step: int, elapsed: float, config: edict, extra: Dict[str, Any] = None,
) -> None:
    if run is None:
        return
    log = {
        **(extra or {}),
        "train/loss": float(metrics.loss),
        "train/mse": float(metrics.mse),
        "train/l1": float(metrics.l1),
        "train/perceptual": float(metrics.perceptual),
        "train/psnr": float(metrics.psnr),
        "train/lr": lr,
        "train/param_update_step": param_update_step,
        "time/elapsed_s": elapsed,
    }
    if math.isfinite(grad_norm):
        log["train/grad_norm"] = grad_norm
    if result.get("theta_e") is not None:  # [P3DCV-KB] predicted camera
        width = batch["image"].shape[-1]
        theta = result.theta_e.detach().float().reshape(-1)
        log["camera/theta_e_deg"] = math.degrees(float(theta.mean()))
        log["camera/f_px"] = float(result.camera_f.detach().float().mean()) * width
        for i, kt in enumerate(result.k_tilde.detach().float().reshape(-1, 4).mean(dim=0).tolist(), start=1):
            log[f"camera/k_tilde{i}"] = kt
        if "cam_mono" in metrics:
            log["camera/reg_mono"] = float(metrics.cam_mono)
            log["camera/reg_prior"] = float(metrics.cam_prior)
            log["camera/reg_prior_weight"] = float(metrics.cam_prior_weight)
        gt = _gt_theta_e(batch)
        if gt is not None and len(gt) == len(theta):
            gt = gt.to(theta.device)
            log["camera/theta_e_gt_deg"] = math.degrees(float(gt.mean()))
            log["camera/theta_e_abs_err_deg"] = math.degrees(float((theta - gt).abs().mean()))
    image_every = int((config.training.get("wandb", None) or {}).get("image_every", 0) or 0)
    if image_every > 0 and (step == 1 or step % image_every == 0):
        try:
            import wandb

            render = result.render[0].detach().float().clamp(0, 1).cpu()  # [v, 3, h, w]
            target = result.get("target_image", batch["image"])[0].detach().float().cpu()
            if target.shape[-2:] != render.shape[-2:]:
                target = F.interpolate(target, size=render.shape[-2:], mode="bilinear", align_corners=False)
            grid = torch.cat([torch.cat(list(target), dim=-1), torch.cat(list(render), dim=-1)], dim=-2)
            log["images/target_top_render_bottom"] = wandb.Image(
                _to_uint8_image(grid), caption=f"step {step}: target (top), render (bottom)"
            )
            # Same grid, contrast-stretched (1st..99th percentile of the non-black
            # pixels, shared by target and render) so that dark scenes are visible.
            lit = grid[grid > 0.01]
            if lit.numel() > 100:
                sample = lit[torch.randperm(lit.numel())[:200000]]
                lo, hi = torch.quantile(sample, 0.01), torch.quantile(sample, 0.99)
                bright = ((grid - lo) / (hi - lo).clamp_min(1e-3)).clamp(0, 1)
                log["images/target_top_render_bottom_bright"] = wandb.Image(
                    _to_uint8_image(bright), caption=f"step {step}: brightened, target (top), render (bottom)"
                )
        except Exception as exc:
            print(f"WARNING: could not log images to W&B ({exc})")
    try:
        run.log(wandb_filter(log, config), step=step)
    except Exception as exc:
        print(f"WARNING: wandb log failed ({exc})")


def curriculum_stage(dataset) -> int:
    """[P3DCV-CURRICULUM] Current curriculum stage index of the training dataset (-1: none)."""
    if hasattr(dataset, "current_stage"):
        return int(dataset.current_stage()[0])
    for sub in getattr(dataset, "datasets", {}).values():
        if hasattr(sub, "current_stage"):
            return int(sub.current_stage()[0])
    return -1


def batch_view_angle_deg(batch: Dict[str, torch.Tensor]) -> float:
    """[P3DCV-CURRICULUM] Largest rotation angle between two views of a sample, batch mean."""
    c2w = batch.get("c2w")
    if not torch.is_tensor(c2w):
        return float("nan")
    rot = c2w[..., :3, :3].float()
    rel = torch.einsum("bvji,bwjk->bvwik", rot, rot)
    cos = ((rel.diagonal(dim1=-2, dim2=-1).sum(-1) - 1.0) * 0.5).clamp(-1.0, 1.0)
    return math.degrees(float(torch.acos(cos).flatten(1).max(dim=1).values.mean()))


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
        camera_lr_mult=float(config.training.get("camera_lr_mult", 1.0)),  # [P3DCV-KB]
    )
    lr_scheduler = configure_lr_scheduler(
        optimizer,
        job_overview.num_param_updates,
        int(config.training.get("warmup", 0)),
        str(config.training.get("scheduler_type", "cosine")),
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
    wandb_run = init_wandb(config, checkpoint_dir, rank)  # [P3DCV-WANDB]
    # [P3DCV-CURRICULUM] held-out validation sets (rank 0 only)
    val_cfg = config.get("validation", None) or {}
    val_every = int(val_cfg.get("every", 0) or 0) if bool(val_cfg.get("enabled", False)) else 0
    val_sets = {}
    if val_every > 0 and is_rank0(rank):
        val_sets = build_validation_datasets(config)
        for name, val_set in val_sets.items():
            print(f"[P3DCV-CURRICULUM] validation set {name}: {len(val_set)} samples "
                  f"from {len(getattr(val_set, 'trajectories', []))} held-out trajectories")
    best_val = None

    def validate(at_step: int) -> None:
        nonlocal best_val
        if not val_sets:
            if world_size > 1 and val_every > 0:
                dist.barrier()
            return
        val_metrics = run_validation(
            model, val_sets, config, device, amp_dtype, amp_enabled,
            loss_fn=lambda res, bat, st: compute_loss(res, bat, config, loss_modules, step=st), step=at_step,
        )
        images = val_metrics.pop("_images", {})
        print(format_validation(at_step, val_metrics))
        key = str(val_cfg.get("best_metric", ""))
        if key and key in val_metrics:
            better = best_val is None or val_metrics[key] > best_val
            if better:
                best_val = val_metrics[key]
                val_metrics["val/best_" + key.split("/", 1)[1].replace("/", "_")] = best_val
                if bool(val_cfg.get("save_best", False)):
                    save_checkpoint(os.path.join(checkpoint_dir, "best.pt"), model, optimizer, lr_scheduler,
                                    at_step, param_update_step, config)
                    print(f"[P3DCV-CURRICULUM] new best {key}={best_val:.4f}, saved best.pt")
        if wandb_run is not None:
            try:
                import wandb

                for level, grid in images.items():
                    val_metrics[f"val_images/{level}"] = wandb.Image(
                        grid, caption=f"step {at_step} {level}: target (top), render (bottom), brightened"
                    )
                wandb_run.log(wandb_filter(val_metrics, config), step=max(at_step, 1))
            except Exception as exc:
                print(f"WARNING: wandb validation log failed ({exc})")
        if world_size > 1:
            dist.barrier()

    if val_every > 0 and bool(val_cfg.get("at_start", True)):
        if is_rank0(rank):
            validate(step)
        elif world_size > 1:
            dist.barrier()
    last_stage = None
    model.train()
    optimizer.zero_grad(set_to_none=True)
    start_time = time.time()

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
        stage = curriculum_stage(dataset)  # [P3DCV-CURRICULUM]
        if is_rank0(rank) and stage != last_stage:
            print(f"[P3DCV-CURRICULUM] step {step}: curriculum stage {stage}")
            last_stage = stage
        if bool(config.training.view_selector.get("use_curriculum", False)) or stage >= 0:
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
                    metrics = compute_loss(result, batch, config, loss_modules, step=step)  # [P3DCV-KB] step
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
                skip_optimizer_step = bool(grad_norm > allowed_gradnorm and (step + 1) > no_pass_steps)
                if skip_optimizer_step and is_rank0(rank):
                    print(
                        f"WARNING: step {step + 1} grad norm too large "
                        f"{float(grad_norm):.6f} > {allowed_gradnorm:.6f}, skipping optimizer step"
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
                print(
                    f"step {step}/{max_steps} "
                    f"param_update_step={param_update_step} "
                    f"loss={metrics.loss.item():.6f} "
                    f"mse={metrics.mse.item():.6f} "
                    f"l1={metrics.l1.item():.6f} "
                    f"perceptual={metrics.perceptual.item():.6f} "
                    f"psnr={metrics.psnr.item():.2f} "
                    f"lr={optimizer.param_groups[0]['lr']:.8f} "
                    f"grad_norm={float(grad_norm):.3f} "
                    f"time={elapsed:.1f}s"
                )
                if result.get("theta_e") is not None:  # [P3DCV-KB]
                    print(format_camera_log(result, batch, metrics))
                wandb_log_step(  # [P3DCV-WANDB]
                    wandb_run, step, metrics, result, batch, optimizer.param_groups[0]["lr"],
                    float(grad_norm), param_update_step, elapsed, config,
                    extra={"train/curriculum_stage": stage, "train/view_angle_max_deg": batch_view_angle_deg(batch)},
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

            if val_every > 0 and step % val_every == 0:  # [P3DCV-CURRICULUM]
                if is_rank0(rank):
                    validate(step)
                elif world_size > 1:
                    dist.barrier()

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
    if wandb_run is not None:  # [P3DCV-WANDB]
        wandb_run.finish()
    cleanup_distributed()


if __name__ == "__main__":
    main()
