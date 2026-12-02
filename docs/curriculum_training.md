# Curriculum training with validation

`config/erayzer_train_kb_curriculum.yaml`, launched with
`sbatch slurm/train_curriculum.sh`. Changed code is marked `[P3DCV-CURRICULUM]`.

## Curriculum

`training.curriculum.stages`: from each `from_step` on (fwd/bwd passes), the
stage's keys replace `training.view_selector`. The training dataset re-reads the
stage every `max_iter_epoch` steps.

| Key | Meaning |
|---|---|
| `type: angle` | View selection by rotation angle (TartanAir, uses the GT poses) |
| `min_frame_dist`, `max_frame_dist` | Span of the 10 views in frames |
| `min_angle_deg`, `max_angle_deg` | Range of the largest rotation between two of the 10 views. The window is shortened (down to 10 consecutive frames) until it fits. If no window of a trajectory fits after `tries` (10) attempts, the closest one is used; `strict: true` skips the trajectory instead |
| `zoom: [lo, hi]` | Random central zoom per sample (same for all views): keeps the central `zoom` part of the image and resizes it back. Same camera model, f / zoom: for the 195° fisheye, θₑ goes from 97.5° (zoom 1) to about 49° (zoom 0.5). Camera diversity without new data |
| `mix_weights: {source: w}` | `dataset.name: mixed` only: the sampling weights of the sources from this stage on, e.g. add DL3DV pinhole later |

W&B: `train/curriculum_stage` and `train/view_angle_max_deg` (largest rotation
between two views, batch mean).

The config trains on two sources from the same TartanAir folder:
`tartanair_fish` (lcam_fish, 195° fisheye) and `tartanair_front` (lcam_front,
90° pinhole, same frames). The stages' `mix_weights` start with the fisheye
only and end at 50/50.

## Validation

* **Held-out environments / trajectories** (`holdout_trajectories` per source, now
  ArchVizTinyHouseDay + Night (same trajectories), HongKong and RetroOffice; or
  `dataset.holdout_fraction`) are removed from training and used only for
  validation. A list entry can be a trajectory (`P006`), a full name, or a whole
  environment (`ArchVizTinyHouseNight`). Without a list, every k-th trajectory
  (sorted by name, k = 1 / fraction) is held out.
* **Levels** (`validation.levels`): each is a fixed, deterministic set of
  samples with its own view selector (and optional `zoom`), so every validation
  sees the same frames. With the mixed config every level is run per source:
  `val/<level>/<source>/<metric>`. `samples_per_trajectory` windows per held-out
  trajectory, at most `max_samples` per level.
* **Metrics** per level (`val/<level>/<metric>` in W&B, and printed): `psnr`,
  `ssim`, `mse` (valid pixels only), `loss`, `RPA@5/15/30` (relative pose
  accuracy), `ray_err_deg`, `fov_err_deg`, `theta_e_deg`, `theta_e_gt_deg`;
  plus a brightened target/render image per level (`val_images/<level>`).
* `validation.every` steps and once before training (`at_start`), rank 0 only,
  eval mode, fixed input/target split. `best_metric` is tracked as
  `val/best_...`; `save_best: true` also writes `best.pt`.

## Resuming

`slurm/train_curriculum.sh` resumes from the newest checkpoint in
`$RUNS_DIR/$RUN_NAME` (same W&B run, same curriculum stage by step), so
resubmitting the same `RUN_NAME` continues after the 24 h limit.

## Tested

On CPU only, with a fake TartanAir archive and a stand-in model: the holdout
split, angle selection per stage, zoom intrinsics, deterministic validation
samples, the stage changes, validation logging and W&B (offline). Not yet run
on the cluster with the real model.
