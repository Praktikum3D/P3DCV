"""Predictors: what `run_test` calls to get a model's output for one batch.

A predictor is any callable ``predict(batch) -> dict``. The batch is what the group loader yields
(see training/camera_dataset.py), already on the device. The returned dict may hold

    render       [b, t, 3, H, W]  rendered target views in [0, 1]           (image metrics)
    target_idx   [b, t] or [t]    which of the v views each render shows      (needed with render)
    c2w          [b, v, 4, 4]     predicted camera to world poses             (pose metrics)
    camera_model str              "pinhole", "fisheye", "kb", "ucm" or "eucm" (camera metrics)
    fxfycxcy     [b, 4] or [b, v, >=4]  predicted intrinsics, normalised by the image size
    camera_params [b, 4]          (alpha, beta) for (E)UCM, (k1..k4) for KB

Anything left out is simply not scored. So a pose-only model returns c2w, a camera calibration
method returns camera_model / fxfycxcy / camera_params, and a reconstruction model returns all.

`ERayZerPredictor` covers the E-RayZer checkpoints of every branch: the pinhole head of main,
alex-developer's (E)UCM head (fxfycxcy with alpha / beta appended, config.model.camera_model) and
colin-tests' KB head (result.radial_coeffs). `GroundTruthPredictor` returns the truth and must
score perfectly; it checks the pipeline. ``--predictor module:attr`` loads any other one.
"""

from __future__ import annotations

import importlib
from contextlib import nullcontext
from typing import Any, Callable, Dict

import torch
from easydict import EasyDict as edict

from training.cameras import MODEL_NAMES

Predictor = Callable[[Dict[str, Any]], Dict[str, Any]]


class GroundTruthPredictor:
    """Returns the ground truth: renders = target images, true poses, true camera."""

    def __init__(self, num_input_views: int = 5) -> None:
        self.num_input_views = int(num_input_views)

    def __call__(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        b, v = batch["image"].shape[:2]
        target_idx = torch.arange(self.num_input_views, v, device=batch["image"].device)
        codes = batch["camera_model"].reshape(-1).tolist()
        if len(set(codes)) != 1:
            raise ValueError("GroundTruthPredictor needs one camera model per batch (use batch size 1)")
        return {
            "render": batch["image"][:, target_idx],
            "target_idx": target_idx,
            "c2w": batch["c2w"],
            "camera_model": MODEL_NAMES[int(codes[0])],
            "fxfycxcy": batch["fxfycxcy"],
            "camera_params": batch["camera_params"],
        }


class ERayZerPredictor:
    """Runs an ERayZer checkpoint of any branch with the protocol's view split.

    The input / target split is pinned for testing: ``random_split`` off and the first and last view
    always inputs (with 10 views and 5 inputs: inputs 0 2 4 6 9, targets 1 3 5 7 8, as in
    colin-tests' evaluate_test.py), whatever the checkpoint's own training config said.
    """

    def __init__(self, config: edict, checkpoint: str, device: torch.device, num_views: int, num_input_views: int) -> None:
        config = edict(config)
        config.inference = False
        config.evaluation = edict(dict(config.get("evaluation", {}) or {}), checkpoint_path=checkpoint)
        config.training.num_views = int(num_views)
        config.training.num_all_views = int(num_views)
        config.training.num_input_views = int(num_input_views)
        config.training.num_target_views = int(num_views) - int(num_input_views)
        config.training.random_split = False
        config.training.force_first_last_in_input = True
        self.config = config
        self.device = device
        self.camera_model = str(config.model.get("camera_model", "pinhole"))

        import evaluate  # the repository's loader of checkpoints

        self.model = evaluate.build_model(config, device, rank=0).eval()
        amp = str(config.training.get("amp_dtype", "bf16")).lower() == "bf16"
        self.amp_dtype = torch.bfloat16 if amp else torch.float16
        self.amp = bool(config.training.get("use_amp", True)) and device.type == "cuda"

    @torch.no_grad()
    def __call__(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        ctx = torch.autocast(device_type=self.device.type, dtype=self.amp_dtype) if self.amp else nullcontext()
        with ctx:
            result = self.model(batch)
        return prediction_from_result(result, batch, self.camera_model)


def prediction_from_result(result: Any, batch: Dict[str, Any], camera_model: str = "pinhole") -> Dict[str, Any]:
    """The predictor dict of an ERayZer forward result, for any branch's camera head.

    Also what training-time validation hands to `evaluation.group_test.score_batch`, so validation
    and the group test compute the same numbers.
    """
    b, v = batch["image"].shape[:2]
    fx = result.fxfycxcy.float().reshape(b, v, -1)
    out: Dict[str, Any] = {
        "render": result.render.float().clamp(0, 1),
        "target_idx": result.target_idx,
        "c2w": result.c2w.float().reshape(b, v, 4, 4),
        "fxfycxcy": fx[..., :4],
    }
    params = torch.zeros(b, 4, device=fx.device)
    model = camera_model
    if result.get("radial_coeffs") is not None:  # colin-tests KB head
        model = "kb"
        params = result.radial_coeffs.float().reshape(b, v, -1)[:, :, :4].mean(1)
    elif fx.shape[-1] >= 5 and model in ("ucm", "eucm"):  # alex-developer (E)UCM head
        params[:, 0] = fx[:, :, 4].mean(1)
        if fx.shape[-1] >= 6:
            params[:, 1] = fx[:, :, 5].mean(1)
    out["camera_model"] = model
    out["camera_params"] = params
    return out


def load_predictor(spec: str, **kwargs: Any) -> Predictor:
    """``module:attr``; a class or factory is called with kwargs, any other callable used as is."""
    module_name, _, attr = spec.partition(":")
    obj = getattr(importlib.import_module(module_name), attr or "predict")
    if isinstance(obj, type) or getattr(obj, "_is_factory", False):
        return obj(**kwargs)
    return obj
