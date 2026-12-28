from __future__ import annotations

import argparse
import importlib
import inspect
import math
import os
import random
import time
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
from training.geometry_losses import plucker_losses, schedule_value  # [P3DCV-PLUCKER]
from training.gt_losses import gt_losses, schedule_value as gt_schedule_value  # [P3DCV-GT]
from training.cameras import MODEL_NAMES  # [P3DCV-GROUP]
from training.datasets import build_dataset as build_config_dataset
from training.datasets import build_validation_datasets  # [P3DCV-CURRICULUM]
from training.validation import format_validation, run_validation  # [P3DCV-CURRICULUM]
from training.wandb_logging import init_wandb, wandb_filter, wandb_log_step  # [P3DCV-WANDB]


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
    pose_loop_lr_mult: float = 1.0,
) -> torch.optim.Optimizer:
    param_dict = {name: param for name, param in model.named_parameters() if param.requires_grad}
    # [P3DCV-KB] the KB camera head can get its own learning rate
    # (training.camera_lr_mult x lr). Its parameters go into separate groups;
    # with the default 1.0 they stay in the usual groups.
    camera_names = set()
    if camera_lr_mult != 1.0:
        camera_names = {name for name in param_dict if ".kb_head." in f".{name}"}
    # [P3DCV-LOOPMAP] the pose-loop mixing layer: own lr (x pose_loop_lr_mult), no weight decay
    loop_names = {name for name in param_dict if name.startswith("pose_loop_mix.")}
    decay_params = [p for n, p in param_dict.items() if p.dim() >= 2 and n not in camera_names | loop_names]
    nodecay_params = [p for n, p in param_dict.items() if p.dim() < 2 and n not in camera_names | loop_names]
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
    if loop_names:
        optim_groups.append({"params": [param_dict[n] for n in sorted(loop_names)],
                             "weight_decay": 0.0, "lr": learning_rate * pose_loop_lr_mult})
        print(f"[P3DCV-LOOPMAP] pose loop: {len(loop_names)} tensors at lr x {pose_loop_lr_mult}, no weight decay")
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
    result: edict, batch: Dict[str, torch.Tensor], config: edict, loss_modules: edict, step: int = 0,
    geometry: bool = False,
    supervised: bool = False,
) -> edict:
    """geometry: also add the Plücker losses (training.geometry_losses); supervised: also add the
    ground-truth losses (training.gt_losses). Training steps only."""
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
    if geometry:
        add_geometry_losses(metrics, result, batch, config, step)  # [P3DCV-PLUCKER]
    if supervised:
        add_gt_losses(metrics, result, batch, config, step)  # [P3DCV-GT]
    return metrics


def add_geometry_losses(metrics: edict, result: edict, batch: Dict[str, torch.Tensor], config: edict, step: int) -> None:
    """[P3DCV-PLUCKER] training.geometry_losses: Plücker reciprocal and ray distance on the
    matches of the batch (dataset.correspondences), each weight x its schedule multiplier."""
    cfg = config.training.get("geometry_losses", None) or {}
    if not cfg or not bool(cfg.get("enabled", True)) or "corr_uv" not in batch:
        return
    terms = {}
    for name in ("plucker_reciprocal", "ray_distance", "line_distance", "reprojection"):
        entry = cfg.get(name, None) or {}
        terms[name] = float(entry.get("weight", 0.0)) * schedule_value(entry.get("schedule"), step)
    if not any(w > 0 for w in terms.values()):
        return
    h, w = int(config.model.target_image.height), int(config.model.target_image.width)
    with torch.autocast(device_type=metrics.loss.device.type, enabled=False):
        geo = plucker_losses(result, batch, cfg, w, h)
    for name, weight in terms.items():
        if weight > 0:
            metrics.loss = metrics.loss + weight * geo[name]
        metrics[f"geo_{name}"] = geo[name].detach()
        metrics[f"geo_{name}_weight"] = weight
    metrics.geo_corr_count = geo["corr_count"].detach()
    if "reprojection_px_median" in geo:
        metrics.geo_reprojection_px_median = geo["reprojection_px_median"]
    if "line_distance_median" in geo:
        metrics.geo_line_distance_median = geo["line_distance_median"]
        metrics.geo_line_distance_count = geo["line_distance_count"].detach()
    if "reciprocal_deg_median" in geo:
        metrics.geo_reciprocal_deg_median = geo["reciprocal_deg_median"]


GT_TERMS = ("ray", "fov", "pose_rot", "pose_trans")


def add_gt_losses(metrics: edict, result: edict, batch: Dict[str, torch.Tensor], config: edict, step: int) -> None:
    """[P3DCV-GT] training.gt_losses: camera rays, FOV and relative poses against the ground truth
    of the TartanAir augmentation, each weight x the common schedule (the GT stage)."""
    cfg = config.training.get("gt_losses", None) or {}
    if not cfg or not bool(cfg.get("enabled", True)):
        return
    stage = gt_schedule_value(cfg.get("schedule"), step)
    weights = {name: float((cfg.get(name, None) or {}).get("weight", 0.0)) * stage for name in GT_TERMS}
    metrics.gt_weight = stage
    if not any(w > 0 for w in weights.values()):
        return
    h, w = int(config.model.target_image.height), int(config.model.target_image.width)
    with torch.autocast(device_type=metrics.loss.device.type, enabled=False):
        gt = gt_losses(result, batch, cfg, w, h)
    for name, weight in weights.items():
        if weight > 0:
            metrics.loss = metrics.loss + weight * gt[name]
        metrics[f"gt_{name}"] = gt[name].detach()
    if "ray_err_deg" in gt:
        metrics.gt_ray_err_deg = gt["ray_err_deg"]
    metrics.gt_n_samples = gt["n_samples"].detach()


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
    # [P3DCV-GROUP] per true camera model when the group loader gives it, else per family
    family, names = batch.get("camera_model"), MODEL_NAMES
    if not torch.is_tensor(family):
        family, names = batch.get("camera_family"), {0: "pinhole", 1: "kb"}
    if torch.is_tensor(family):
        family = family.reshape(family.shape[0], -1)[:, 0].to(result.theta_e.device)
        for fam in sorted(set(family.tolist())):
            name = names.get(int(fam), str(fam))
            line += f" | {name}: {summary(family == fam)}"
    return line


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
        pose_loop_lr_mult=float(config.training.get("pose_loop_lr_mult", 1.0)),  # [P3DCV-LOOPMAP]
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
                    metrics = compute_loss(result, batch, config, loss_modules, step=step, geometry=True, supervised=True)  # [P3DCV-KB] step, [P3DCV-PLUCKER], [P3DCV-GT]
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
                    + (f" pose_loop={getattr(getattr(model, 'module', model), 'last_pose_loop_passes', 0)}"
                       if getattr(getattr(model, 'module', model), 'pose_loop_enabled', False) else "")  # [P3DCV-LOOPMAP]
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
