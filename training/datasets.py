from __future__ import annotations

import copy
from typing import Any

from easydict import EasyDict as edict
from torch.utils.data import Dataset

from training.camera_dataset import DL3DVCameraDataset
from training.curriculum_camera_dataset import CurriculumCameraTartanAirDataset
from training.dl3dv_dataset import DL3DVDataset
from training.mixed_dataset import MixedDataset  # [P3DCV-KB]
from training.tartanair_dataset import TartanAirDataset


def _get_section(config: edict, name: str) -> edict:
    value = config.get(name, edict())
    if isinstance(value, dict):
        return edict(value)
    return value


def _get_dataset_name(config: edict) -> str:
    dataset = config.get("dataset", None)
    if isinstance(dataset, str):
        return dataset
    if isinstance(dataset, dict):
        name = dataset.get("name")
        if name:
            return str(name)
    training = _get_section(config, "training")
    if training.get("dataset"):
        return str(training.dataset)
    return ""


def _get_manifest_path(config: edict, split: str) -> str:
    dataset = _get_section(config, "dataset")
    split_key = f"{split}_manifest_path"
    manifest_path = dataset.get(split_key) or dataset.get("manifest_path")
    if manifest_path:
        return str(manifest_path)

    raise ValueError(
        f"config.dataset.{split_key} or config.dataset.manifest_path is required"
    )


def _get_tartanair_path(config: edict, split: str) -> str:
    dataset = _get_section(config, "dataset")
    for key in (f"{split}_path", f"{split}_manifest_path", "data_path", "manifest_path"):
        value = dataset.get(key)
        if value:
            return str(value)
    raise ValueError(
        f"config.dataset.{split}_path or config.dataset.data_path is required for tartanair"
    )


def _curriculum_stages(training: edict, split: str) -> list:
    """[P3DCV-CURRICULUM] training.curriculum.stages, for the train split only."""
    if split != "train":
        return []
    curriculum = training.get("curriculum", None) or {}
    return [dict(stage) for stage in (curriculum.get("stages", None) or [])]


def _data_repeat(config: edict, split: str) -> int:
    """data_repeat for train; [P3DCV-CURRICULUM] validation.samples_per_trajectory
    (different deterministic samples of each held-out trajectory) for val; 1 for eval."""
    if split == "train":
        return int(config.get("data_repeat", 1))
    if split in ("val", "test"):  # [P3DCV-TEST] the test split samples like validation
        return int((_get_section(config, "validation") or {}).get("samples_per_trajectory", 4))
    return 1


def build_dataset(config: edict, *, split: str) -> Dataset[Any]:
    """split: "train", "eval" (dataset.eval_path / eval manifest, as before) or
    [P3DCV-CURRICULUM] "val" (the held-out trajectories of the training data,
    deterministic samples)."""
    dataset_name = _get_dataset_name(config)
    dataset = _get_section(config, "dataset")
    training = _get_section(config, "training")

    if dataset_name == "dl3dv":
        return DL3DVDataset(
            _get_manifest_path(config, "eval" if split == "val" else split),  # [P3DCV-TEST] test: test_manifest_path
            image_size=int(config.model.image_tokenizer.image_size),
            patch_size=int(config.model.image_tokenizer.patch_size),
            num_views=int(training.num_views),
            num_input_views=int(training.num_input_views),
            view_selector=dict(training.view_selector),
            covisibility_root=dataset.get("covisibility_root"),
            feature_similarity_root=dataset.get("feature_similarity_root"),
            center_crop=bool(training.get("center_crop", True)),
            random_shuffle=bool(training.get("random_shuffle", False)),
            max_resample_tries=int(training.get("max_resample_tries", 100)),
            # [P3DCV-TEST] val / test: every scene once (a DL3DV scene has exactly 10 images,
            # so repeats would be identical samples)
            data_repeat=1 if split in ("val", "test") else _data_repeat(config, split),
            is_eval=split in ("eval", "val", "test"),
        )

    if dataset_name == "tartanair":
        # [P3DCV-CURRICULUM] the val split reads the training data and keeps the held-out trajectories
        has_holdout = bool(dataset.get("holdout_trajectories")) or float(dataset.get("holdout_fraction", 0) or 0) > 0
        return TartanAirDataset(
            _get_tartanair_path(config, "train" if split in ("val", "test") else split),
            image_size=int(config.model.image_tokenizer.image_size),
            patch_size=int(config.model.image_tokenizer.patch_size),
            num_views=int(training.num_views),
            num_input_views=int(training.num_input_views),
            view_selector=dict(training.view_selector),
            camera_name=dataset.get("camera_name"),
            trajectories=dataset.get("trajectories"),  # [P3DCV-OVERFIT]
            center_crop=bool(training.get("center_crop", True)),
            random_shuffle=bool(training.get("random_shuffle", False)),
            max_resample_tries=int(training.get("max_resample_tries", 100)),
            data_repeat=_data_repeat(config, split),
            is_eval=split in ("eval", "val", "test"),
            # [P3DCV-CURRICULUM]
            curriculum=_curriculum_stages(training, split),
            holdout_trajectories=dataset.get("holdout_trajectories"),
            holdout_fraction=float(dataset.get("holdout_fraction", 0) or 0),
            holdout_role=(
                split if split in ("val", "test") else ("train" if split == "train" and has_holdout else None)
            ),
            eval_seed=int(dataset.get("eval_seed", 0)),
            test_trajectories=dataset.get("test_trajectories"),  # [P3DCV-TEST]
            zoom=dataset.get("zoom"),
        )

    if dataset_name == "mixed":
        # [P3DCV-KB] config.dataset.mix: {<source>: {weight: w, <that source's dataset keys>}}.
        # The source key is the dataset name unless the entry sets "name".
        mix = dataset.get("mix") or {}
        if not mix:
            raise ValueError("config.dataset.mix is required for dataset.name: mixed")
        datasets, weights = {}, {}
        for source, entry in mix.items():
            entry = dict(entry)
            weights[source] = float(entry.pop("weight", 1.0))
            entry.setdefault("name", source)
            entry.setdefault("source_name", source)  # [P3DCV-GROUP] the source of each report row
            sub_config = copy.deepcopy(config)
            # [P3DCV-FREEZE] a source can bring its own view selector (e.g. DL3DV,
            # which has no "angle" selector); it then ignores the curriculum stages
            own_selector = entry.pop("view_selector", None)
            if own_selector:
                sub_config.training.view_selector = edict(dict(own_selector))
                sub_config.training.curriculum = None
            sub_config.dataset = edict(entry)
            datasets[source] = build_dataset(sub_config, split=split)
        return MixedDataset(
            datasets, weights, seed=int(dataset.get("mix_seed", 0)),
            stages=_curriculum_stages(training, split),  # [P3DCV-CURRICULUM] per-stage mix_weights
        )

    if dataset_name == "tartanair_cameras":
        # Group loader (docs/group_benchmark.md): TartanAir through any camera, on the group split.
        # split "eval" reads dataset.eval_split of the group split file (val unless set).
        group_split = split if split in ("train", "val", "test") else str(dataset.get("eval_split", "val"))
        # [P3DCV-GROUP] this branch's subclass keeps the angle curriculum and the validation levels
        return CurriculumCameraTartanAirDataset(
            str(dataset.get("data_path") or _get_tartanair_path(config, "train")),
            split=group_split,
            split_file=dataset.get("split_file"),
            cameras=dataset.get("cameras", "native"),
            supersample=int(dataset.get("supersample", 2)),
            windows_per_trajectory=int(dataset.get("windows_per_trajectory", 2)),
            eval_frame_dist=dataset.get("eval_frame_dist"),
            seed=int(dataset.get("seed", 0)),
            source_name=str(dataset.get("source_name", "tartanair")),
            image_size=int(config.model.image_tokenizer.image_size),
            patch_size=int(config.model.image_tokenizer.patch_size),
            num_views=int(training.num_views),
            num_input_views=int(training.num_input_views),
            view_selector=dict(training.view_selector),
            camera_name=dataset.get("camera_name", "lcam_fish"),
            center_crop=True,
            random_shuffle=bool(training.get("random_shuffle", False)),
            max_resample_tries=int(training.get("max_resample_tries", 100)),
            data_repeat=int(config.get("data_repeat", 1)),
            curriculum=_curriculum_stages(training, split),  # [P3DCV-CURRICULUM]
        )

    if dataset_name == "dl3dv_cameras":
        # [P3DCV-GROUP] DL3DV with the batch fields of the group loader (camera, data_mask, ids),
        # so it can be mixed with tartanair_cameras sources.
        sub = copy.deepcopy(config)
        sub.dataset = edict({**dict(dataset), "name": "dl3dv"})
        return DL3DVCameraDataset(build_dataset(sub, split=split), source_name=str(dataset.get("source_name", "dl3dv")))

    if dataset_name == "video_frames":
        # [P3DCV-VIDEO] unannotated frame sequences (training/video_frames_dataset.py)
        from training.video_frames_dataset import VideoFramesDataset

        vs = dict(dataset.get("frames", None) or {})
        return VideoFramesDataset(
            str(dataset.data_path),
            image_size=int(config.model.image_tokenizer.image_size),
            num_views=int(training.num_views),
            split=split,
            min_frame_dist=int(vs.get("min_frame_dist", 9)),
            max_frame_dist=int(vs.get("max_frame_dist", 45)),
            frame_stride=int(vs.get("stride", 1)),
            frame_glob=str(dataset.get("frame_glob", "*")),
            # [P3DCV-VIDEO] val_sequences (fnmatch patterns) are held out of training and are the
            # val / test set
            sequences=dataset.get("val_sequences") if split in ("val", "test", "eval") else dataset.get("sequences"),
            exclude=list(dataset.get("exclude") or []) + ([] if split in ("val", "test", "eval") else list(dataset.get("val_sequences") or [])),
            data_repeat=int(config.get("data_repeat", 1)),
            seed=int(dataset.get("seed", 0)),
            source_name=str(dataset.get("source_name", "video")),
        )

    raise ValueError(f"Unsupported config.dataset.name: {dataset_name!r}")


def build_validation_datasets(config: edict, split: str = "val") -> "dict[str, Dataset[Any]]":
    """[P3DCV-CURRICULUM] One deterministic validation set per level (and per
    source for a mixed dataset), from config.validation:

        validation:
          levels:
            - {name: easy, type: angle, min_frame_dist: 9, max_frame_dist: 15, max_angle_deg: 10}
            - {name: hard, type: angle, min_frame_dist: 20, max_frame_dist: 45, min_angle_deg: 15, max_angle_deg: 60}

    A level's keys replace training.view_selector; "zoom" (a number) zooms the
    images (legacy tartanair only); [P3DCV-GROUP] "cameras" replaces the cameras of
    the resampled tartanair_cameras sources (native ones keep theirs). Returns {"<level>" or "<level>/<source>": dataset}.
    [P3DCV-TEST] split="test": the same levels on the test trajectories / scenes."""
    validation = _get_section(config, "validation")
    levels = validation.get("levels", None) or [{"name": "default"}]
    dataset = _get_section(config, "dataset")
    out = {}
    for level in levels:
        level = dict(level)
        name = str(level.pop("name"))
        zoom = level.pop("zoom", None)
        level_cameras = level.pop("cameras", None)  # [P3DCV-GROUP] e.g. {mode: list, list: [...]}
        sub = copy.deepcopy(config)
        sub.training.view_selector = edict({**dict(config.training.view_selector), **level, "use_curriculum": False})
        sub.training.curriculum = None
        sources = (
            {src: dict(entry) for src, entry in (dataset.get("mix") or {}).items()}
            if _get_dataset_name(config) == "mixed"
            else {None: None}
        )
        for source, entry in sources.items():
            cfg = copy.deepcopy(sub)
            if entry is not None:
                # [P3DCV-VIDEO] unannotated sources are validated (PSNR only) only with held-out
                # sequences (val_sequences); each level then reads them like the other sources
                if entry.get("name") == "video_frames" and not entry.get("val_sequences"):
                    continue
                entry.pop("weight", None)
                entry.setdefault("name", source)
                entry.setdefault("source_name", source)
                own_selector = entry.pop("view_selector", None)
                if own_selector:
                    # [P3DCV-FREEZE] a source with its own view selector (DL3DV) is
                    # validated once, with that selector, as "val/<source>/..."
                    if source in out:
                        continue
                    cfg = copy.deepcopy(config)
                    cfg.training.view_selector = edict({**dict(own_selector), "use_curriculum": False})
                    cfg.training.curriculum = None
                    cfg.dataset = edict(entry)
                    out[source] = build_dataset(cfg, split=split)
                    continue
                cfg.dataset = edict(entry)
            if zoom is not None:
                if cfg.dataset.get("name") == "tartanair_cameras":
                    raise ValueError(f"validation level {name}: zoom does not apply to tartanair_cameras, give it cameras instead")
                cfg.dataset.zoom = [float(zoom), float(zoom)]
            if level_cameras is not None and cfg.dataset.get("cameras", "native") != "native":
                cfg.dataset.cameras = level_cameras
            out[name if source is None else f"{name}/{source}"] = build_dataset(cfg, split=split)
    return out
