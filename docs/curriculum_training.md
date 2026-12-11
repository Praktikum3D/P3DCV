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

## Frozen backbone + DL3DV

`config/erayzer_train_kb_frozen_dl3dv.yaml`, launched with
`sbatch slurm/train_frozen_dl3dv.sh`. Changed code is marked `[P3DCV-FREEZE]`.

* **`training.freeze`**: `{enabled: true, trainable: [prefix, ...]}`. Only
  parameters whose name starts with a prefix are trained; the others keep the
  `erayzer_multi.pt` weights and are left out of the optimizer. Gradients still
  flow through frozen layers. Default: `pose_predictor.kb_head`,
  `input_pose_tokenizer`, `pe_embedder_plucker`, `mlp_fuse`, `camera_token` and
  the last 4 pose-encoder blocks `transformer_encoder.12`-`.15` (33.05M of
  246.4M parameters). The log prints `[P3DCV-FREEZE] trainable ...` at the start.
  Run 1 (`kb-frozen-dl3dv`) trained only the first four groups (4.73M): it
  learned the DL3DV pinhole (θₑ 29.8° vs GT 31.3°) but gave fisheye and pinhole
  the same θₑ (~29°, fisheye GT 97.5°), because the frozen encoder's camera
  tokens do not separate the two cameras. Run 2 (`kb-frozen-dl3dv-enc`, the
  script's default now) also trains the encoder blocks that make those tokens.
* **DL3DV as a third source** (`dataset.mix.dl3dv`, weight 0.3 in every stage).
  The script unpacks `data/dl3dv/benchmark_fd96.zip` to the node and keeps 20
  of its 140 scenes for validation (`val/dl3dv/<metric>`,
  `$RUN_DIR/holdout_scenes.txt`). A mix entry can now bring its own
  `view_selector`; it then ignores the curriculum stages.
* θₑ learns from step 0 (camera_schedule). lr 1e-4, KB head 5e-4
  (`camera_lr_mult: 5`); run 1 used 2e-4 for everything.

Tested on CPU: parameter counts, that only the four trainable groups get
gradients (with a stand-in renderer) and the frozen ones none, the three-source
mix per stage, and the DL3DV preparation and validation set on a fake archive.

## Test set (slides and report)

Three-way split, the same for every run (`[P3DCV-TEST]`):

| | TartanAir (fisheye + pinhole) | DL3DV |
|---|---|---|
| Train | the other 9 environments | 100 scenes |
| Validation (model selection) | ArchVizTinyHouseDay/Night, HongKong, RetroOffice | 20 scenes |
| **Test** (never trained, never validated) | **AmericanDiner, DesertGasStation** (`test_trajectories`) | **20 scenes** (`prepare_dl3dv_train.py --test 20`) |

`sbatch --export=ALL,RUNS="name=<run folder or .pt> ..." slurm/evaluate_test.sh`:

1. The first time, writes the test set to `data/test_set_v1` as plain folders
   (`scripts/export_test_scenes.py`): every validation level (easy, medium,
   hard, zoom06) × camera on the test environments, 4 windows per trajectory,
   plus the DL3DV test scenes; 10 images + `meta.json` (GT camera, poses) each.
   After that the set stays fixed.
2. Evaluates each run and bare E-RayZer (`erayzer_multi.pt`, pinhole head) on
   those folders (`scripts/evaluate_test.py`): inputs 0, 2, 4, 6, 9, held-out
   targets 1, 3, 5, 7, 8. Writes `summary.md` (one table per metric, runs as
   columns), `summary.csv`, `per_sample.csv` and target/render images to
   `~/runs/test_eval/<date>-<job>/`.

The notebook opens any test sample with `TEST_SCENE = "<folder>"`
(`TEST_SCENE = "list"` lists them) and prints the GT camera next to the prediction.

Since the curriculum run started before this split, it has trained on
AmericanDiner and DesertGasStation: its test numbers on TartanAir are not
clean. Runs started from now on are.

## Progressive cameras on the group loader

`config/erayzer_train_kb_group_progressive.yaml` is `erayzer_train_kb_group_full.yaml` (nothing
frozen, group split, same lr and `camera_schedule`) with a camera curriculum. Changed code is
marked `[P3DCV-CAMCURRICULUM]` (`training/curriculum_camera_dataset.py`): a stage of
`training.curriculum.stages` may set `cameras` (same spec as `dataset.cameras`), which the
resampled `lcam_fish` source draws its training cameras from from that step on. Native sources
(`lcam_front`), DL3DV and the val / test sets are not affected; `mix_weights` sets the source mix.

| from step | cameras of the fish source | mix fish / front / dl3dv |
| --- | --- | --- |
| 0 | equidistant only, FOV 170-195 | 1.0 / 0 / 0 |
| 2000 | equidistant 150-195 (80%), mild KB and UCM (10% each) | 0.9 / 0.1 / 0 |
| 4000 | wider ranges, + pinhole 80-110 (5%) | 0.75 / 0.15 / 0.1 |
| 6000 | almost the full ranges | 0.6 / 0.18 / 0.22 |
| 8000 | the full mix of the base config | 0.5 / 0.2 / 0.3 |

The view windows are not scheduled (9-45 frames, at most 60 degrees, from step 0).
