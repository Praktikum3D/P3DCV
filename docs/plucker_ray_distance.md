# Plücker ray losses on matched pixels (branch colin-plucker-ray-distance)

Photometric loss alone barely constrains the camera: any scene is self-consistent with any
camera, so the KB head drifts slowly (fisheye θₑ plateaus about 30° below the truth in earlier
runs). This branch adds two geometric losses that use **pixel correspondences** between the views.

## Where do the correspondences come from?

Not from the Plücker rays. The reciprocal product of two rays (d₁, m₁), (d₂, m₂),

    d₁·m₂ + d₂·m₁ = (o₂ − o₁)·(d₁ × d₂),

is zero exactly when the two lines meet. For one pixel of view A every pixel on its epipolar curve
in view B passes this test, so it checks a match but cannot find one. Matches come from the images:

* `dataset.correspondences.matcher: sift`: OpenCV SIFT on the final 256 px views (after the camera
  remap, so no coordinate mapping), keypoints only inside the data mask, Lowe ratio 0.8 and mutual
  nearest neighbour, 128 best matches per pair, pairs (i, i+1) and (i, i+2) → 17 pairs per sample.
  With 512 features about 0.35 s per sample on one CPU core (measured in the CPU test), hidden by
  6 dataloader workers. Training samples only.
* A precomputed RoMa matcher (DINOv2 coarse + CNN refinement, sub-pixel) is the next backend if
  these losses help: same batch fields, read from a cache.

## The losses (training/geometry_losses.py)

For a match (p in view a, q in view b): rays from the predicted KB camera and predicted poses.

1. **Plücker reciprocal**: r = |t·(d_a × d_b)|, t the unit baseline: the reciprocal product
   divided by the baseline length, i.e. the sine of the angle between d_a and the epipolar plane.
   No depth; constrains camera, rotation and baseline direction. Works on any view pair.
2. **Ray distance**: if view a is an input view, its Gaussian for pixel p sits at X = o_a + t·d_a
   (predicted depth). r = |(X − o_b) × d_b| / |X − o_b|, the sine of the reprojection angle seen
   from o_b. Ties depth, pose and camera together.

Both go through a Cauchy function (scale `robust_c`, 0.01 for the reciprocal, 0.05 for the
distance) weighted by the SIFT confidence; pairs with a vanishing baseline are dropped.
`detach_pose` / `detach_camera` restrict which predictions learn from them.

## Config and run

`config/erayzer_train_kb_plucker.yaml` = `erayzer_train_kb_group_full.yaml` + `dataset.correspondences`
+ `training.geometry_losses` (both weights 1, ramped in from step 500 to 1500). Compare with
kb-group-full on the group test. W&B: `loss/geo_*` (residuals, median epipolar angle, matches per sample).

    sbatch --job-name=kb-plucker --export=ALL,CONFIG=config/erayzer_train_kb_plucker.yaml,RUN_NAME=kb-plucker slurm/train_frozen_dl3dv.sh

Tests: `python -m pytest tests/test_plucker_losses.py -q` (zero at the true camera, larger for a
wrong focal length, gradient towards the truth, SIFT recovers a known shift).

## v2 (after kb-plucker v1, job 35192)

v1 (reciprocal + ray distance, weight 1 from step 500) kept the camera at its prior for 8k steps:
hard fish ray error 39.9° at step 7k vs 15.4° (kb-group-full) and 7.1° (kb-group-prog), PSNR on par.
Stopped at 8k, group test in results/group_test/kb-plucker-s8000-test.

Likely causes: (1) the losses started at step 500 while the camera was frozen at the 21.8° prior,
so poses and depths fitted the wrong camera; (2) angular residuals scale with the angular size of
a pixel. The exact line-line distance |t·(d_a×d_b)|/|d_a×d_b| (term `line_distance`) was tested
too: with 1.5 px match noise it is ill-conditioned for small parallax and not minimal at the truth.

v2 uses only `reprojection`: the 3D point of an input pixel (predicted Gaussian centre) projected
into the matched view with the predicted KB camera, error in pixels (Cauchy c = 2 px, capped at
64 px, unprojectable points count as 64 px), weight 0.02, ramped in from step 2000 to 4000.
Test: minimum exactly at the true focal length under match noise, gradient towards it.
Run: kb-plucker-v2.
