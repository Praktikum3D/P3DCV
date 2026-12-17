# Supervised first stage on the TartanAir augmentation ground truth (branch colin-gt-supervision)

The group loader resamples every TartanAir fisheye frame to a random camera (fisheye, KB, UCM,
pinhole) and TartanAir has exact poses, so every TartanAir training sample comes with its exact
camera and poses. This branch trains on that ground truth first, then hands over to the usual
self-supervised (photometric) training.

## Losses (training/gt_losses.py)

| term | what | weight |
|---|---|---|
| `ray` | per-pixel camera ray error vs the GT camera on a 32x32 grid, chord = 2 sin(angle/2); covers FOV and distortion for every camera model | 1.0 |
| `fov` | \|θₑ − θₑ,gt\| on the KB head's FOV parameter (rad) | 0.5 |
| `pose_rot` | relative rotation of every view pair, Frobenius chord | 0.5 |
| `pose_trans` | relative translation direction of every pair (scale free) | 0.5 |

Only TartanAir samples (`sources`); DL3DV (COLMAP poses) stays self-supervised.
Schedule (all terms): weight x 1 until step 3000, linear to 0 at step 6000, off afterwards.
The KB camera learns from step 0 (θₑ, k1, k2; all four k from 1000) instead of being held at the
pinhole prior for the first 1000 steps.

## Config and run

`config/erayzer_train_kb_gt_stage.yaml` = `erayzer_train_kb_group_full.yaml` + `training.gt_losses`
+ the earlier camera unlock. W&B: `loss/gt_*` (terms, stage weight, ray error in degrees).

    sbatch --job-name=kb-gt-stage --export=ALL,CONFIG=config/erayzer_train_kb_gt_stage.yaml,RUN_NAME=kb-gt-stage slurm/train_frozen_dl3dv.sh

The question it answers: does the camera stay correct once the GT is switched off (6k to 20k), and
does starting from a correct camera fix the DL3DV / photometric quality gap of kb-group-full?

Tests: `python -m pytest tests/test_gt_losses.py -q`.
