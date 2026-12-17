# ScanNet++ DSLR (real fisheye) — `[P3DCV-SCANNETPP]`

ScanNet++ is already on the cluster, read-only and packed: `/mnt/datasets/scannetpp`
(`scannetpp_dslr.zip` 372 GB, `splits.zip`, ...). Nothing is copied into our quota: a job mounts the
zips with `mount-zip` (FUSE, files are read lazily) on the node before entering the container,
see `slurm/mount_scannetpp.sh`. Measured in job 35377: the DSLR zip mounts at once and is visible in
the container; decoding + resizing one 1752 x 1168 JPEG to 256 px takes ~37 ms (10 views ~0.4 s per
sample per worker, below our ~1 s per step), so no preprocessed cache is needed.

## What a sample is

`training/scannetpp_dataset.py`, dataset name `scannetpp_cameras`, the batch format of the group
loader (`training/camera_dataset.py`):

* images: `dslr/resized_images/*.JPG`, the largest square around the principal point, resized;
* camera: the scene's `OPENCV_FISHEYE` calibration = Kannala-Brandt with its own k1..k4, so the
  ground truth is exact (`camera_model` kb, `gt_radial_coeffs` = k1..k4, `fxfycxcy` of the crop;
  about 105 degrees across the 1168 px square);
* poses: COLMAP's, from `dslr/nerfstudio/transforms.json`, converted from OpenGL to OpenCV;
  frames flagged `is_bad` are dropped;
* `data_mask`: all ones (full frame DSLR, no image circle).

## Splits

`test` = the official `nvs_sem_val` scenes; `val` = `val_scenes` (20) scenes drawn with the seed
from `nvs_sem_train`; `train` = the rest of `nvs_sem_train`. Only scenes present in the DSLR zip.

## Use

* Training / validation: `config/erayzer_train_kb_gt_reproj_scannetpp.yaml` (kb-gt-reproj + a
  `scannetpp` source with weight 0, validated as `val/scannetpp/...`); launch with `SCANNETPP=1`
  so `slurm/train_frozen_dl3dv.sh` mounts the data. Raise the weight to train on it.
* Test: `sbatch --export=ALL,RUN=<run> slurm/group_test_scannetpp.sh`
  (`config/group_test_scannetpp_v1.yaml`, its own report next to the v1 group test).
