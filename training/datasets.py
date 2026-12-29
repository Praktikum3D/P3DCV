from __future__ import annotations

import copy
from typing import Any

from easydict import EasyDict as edict
from torch.utils.data import Dataset

from training.camera_augmentation import DEFAULT_SUPERSAMPLE
from training.camera_dataset import CameraTartanAirDataset, DL3DVCameraDataset
from training.dl3dv_dataset import DL3DVDataset
from training.line_detection import DEFAULT_MAX_COUNT, DEFAULT_MIN_LENGTH, DEFAULT_NUM_SAMPLES
from training.mixed_dataset import MixedDataset
from training.tartanair_dataset import DEFAULT_LINE_NATIVE_SIZE, TartanAirDataset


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


def build_dataset(config: edict, *, split: str) -> Dataset[Any]:
    dataset_name = _get_dataset_name(config)
    dataset = _get_section(config, "dataset")
    training = _get_section(config, "training")

    if dataset_name == "dl3dv":
        return DL3DVDataset(
            _get_manifest_path(config, split),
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
            data_repeat=int(config.get("data_repeat", 1)),
            is_eval=split == "eval",
        )

    if dataset_name == "tartanair":
        return TartanAirDataset(
            _get_tartanair_path(config, split),
            image_size=int(config.model.image_tokenizer.image_size),
            patch_size=int(config.model.image_tokenizer.patch_size),
            num_views=int(training.num_views),
            num_input_views=int(training.num_input_views),
            view_selector=dict(training.view_selector),
            camera_name=dataset.get("camera_name"),
            center_crop=bool(training.get("center_crop", True)),
            random_shuffle=bool(training.get("random_shuffle", False)),
            max_resample_tries=int(training.get("max_resample_tries", 100)),
            data_repeat=int(config.get("data_repeat", 1)),
            is_eval=split == "eval",
            camera_augmentation=bool(dataset.get("camera_augmentation", False)),
            camera_aug_mix=dataset.get("camera_aug_mix"),
            camera_aug_supersample=int(dataset.get("camera_aug_supersample", DEFAULT_SUPERSAMPLE)),
            detect_lines=bool(dataset.get("detect_lines", False)),
            line_detector=str(dataset.get("line_detector", "auto")),
            line_min_length=float(dataset.get("line_min_length", DEFAULT_MIN_LENGTH)),
            line_max_count=int(dataset.get("line_max_count", DEFAULT_MAX_COUNT)),
            line_samples=int(dataset.get("line_samples", DEFAULT_NUM_SAMPLES)),
            line_chain=bool(dataset.get("line_chain", True)),
            line_detect_native=bool(dataset.get("line_detect_native", True)),
            line_native_size=int(dataset.get("line_native_size", DEFAULT_LINE_NATIVE_SIZE)),
            line_cache_dir=dataset.get("line_cache_dir"),
        )

    if dataset_name == "mixed":
        # dataset.mix: {<source>: {weight: w, <the dataset keys of that source>}}, the same format as
        # colin-gt-reproj, so both camera heads train on the same mix.
        mix = dataset.get("mix") or {}
        if not mix:
            raise ValueError("config.dataset.mix is required for dataset.name: mixed")
        sources, weights = {}, {}
        for source, entry in mix.items():
            entry = dict(entry)
            weights[source] = float(entry.pop("weight", 1.0))
            entry.setdefault("name", source)
            entry.setdefault("source_name", source)
            sub_config = copy.deepcopy(config)
            own_selector = entry.pop("view_selector", None)
            if own_selector:
                sub_config.training.view_selector = edict(dict(own_selector))
            sub_config.dataset = edict(entry)
            sources[source] = build_dataset(sub_config, split=split)
        return MixedDataset(
            sources,
            weights,
            seed=int(dataset.get("mix_seed", 0)),
            correspondences=dataset.get("correspondences") if split == "train" else None,
        )

    if dataset_name == "dl3dv_cameras":
        # DL3DV with the batch fields of the group loader, so it can be mixed with tartanair_cameras.
        sub_config = copy.deepcopy(config)
        sub_config.dataset = edict({**dict(dataset), "name": "dl3dv"})
        return DL3DVCameraDataset(
            build_dataset(sub_config, split=split), source_name=str(dataset.get("source_name", "dl3dv"))
        )

    if dataset_name == "tartanair_cameras":
        # Group loader (docs/group_benchmark.md): TartanAir through any camera, on the group split.
        # split "eval" reads dataset.eval_split of the group split file (val unless set).
        group_split = split if split in ("train", "val", "test") else str(dataset.get("eval_split", "val"))
        group_dataset = CameraTartanAirDataset(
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
            detect_lines=bool(dataset.get("detect_lines", False)),
            line_detector=str(dataset.get("line_detector", "auto")),
            line_min_length=float(dataset.get("line_min_length", DEFAULT_MIN_LENGTH)),
            line_max_count=int(dataset.get("line_max_count", DEFAULT_MAX_COUNT)),
            line_samples=int(dataset.get("line_samples", DEFAULT_NUM_SAMPLES)),
            line_chain=bool(dataset.get("line_chain", True)),
            line_detect_native=bool(dataset.get("line_detect_native", True)),
            line_native_size=int(dataset.get("line_native_size", DEFAULT_LINE_NATIVE_SIZE)),
            line_cache_dir=dataset.get("line_cache_dir"),
        )
        # Matches for the epipolar losses (training/epipolar_losses.py), training samples only.
        if dataset.get("correspondences") and group_split == "train":
            from training.correspondences import CorrespondenceBuilder

            group_dataset.correspondences = CorrespondenceBuilder(dict(dataset.correspondences))
        return group_dataset

    raise ValueError(f"Unsupported config.dataset.name: {dataset_name!r}")
