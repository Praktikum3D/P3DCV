# Classical RGB-Only 3D Reconstruction Baseline (SfM + Plane-Sweep MVS)

Reference classical pinhole baseline evaluated on TartanAir V2
(`ArchVizTinyHouseDay / Data_easy / P005`, `lcam_front` 640x640 pinhole).
Only raw RGB images are passed to the reconstruction pipeline; ground-truth
poses, focal length and depth maps are loaded post-hoc for evaluation.

## Pipeline (`reconstruct_3d.py`)

1. **Split (`P005`, 118 frames):** 59 even frames as RGB-only inputs, 59 odd
   frames held out for novel-view evaluation.
2. **SfM (`pycolmap`):** SIFT extraction, sequential matching (`overlap=10`),
   incremental mapping and global bundle adjustment with `SIMPLE_PINHOLE`
   self-calibration (`default_focal_length_factor=0.6`, `random_seed=42`).
3. **MVS (`PlaneSweepMVS`):** 128 inverse-depth planes at 320x320 with 7x7 ZNCC,
   best-3 neighbour aggregation and parabolic sub-plane refinement.
4. **Fusion and rendering:** Multi-view geometric consistency filtering
   (>= 2 views, < 1.5 px reproj, < 2% rel depth), 1 cm voxel fusion and
   Z-buffered splatting.

## Results (`metrics.json`, runtime 155.8 s on Apple M3 Pro)

| Stage | Metric | Result |
| --- | --- | --- |
| SfM (`pycolmap`) | Registered input views | 59 / 59 (100%) |
| | Sparse 3D points / reproj error | 2,149 pts / 0.65 px |
| | Self-calibrated focal length | 321.58 px vs 320.0 px GT (0.49% error) |
| | Trajectory ATE RMSE / median | 3.05 cm / 2.23 cm |
| | Rotation error median / max | 0.237 deg / 0.545 deg |
| MVS (PyTorch MPS) | Depth maps / fused samples | 57 maps / 839,549 samples |
| | Depth AbsRel median / mean | 2.03% / 5.57% |
| | Depth accuracy (d<1.05 / d<1.10) | 78.6% / 89.9% |
| Dense 3D Cloud | Fused points (1 cm voxel) | 556,395 points |
| | 3D surface accuracy median / < 5 cm | 2.80 cm / 74.4% |
| Novel Views | Held-out views (59 / 59) | PSNR 14.77 dB (coverage 47.7%) |

## Visuals

![Dollhouse 3D point cloud](images/dollhouse_view.png)
![COLMAP trajectory vs GT](images/fig_trajectory.png)
![Plane-sweep MVS depth vs GT](images/fig_mvs_depth.png)
![Held-out novel view](images/novel_view_frame_001.png)

## Context for P3DCV

This classical baseline serves as a pinhole reference point: it achieves
centimeter-level geometry on textured pinhole scenes (3.05 cm ATE, 2.80 cm 3D
accuracy), but requires slow per-scene optimization, leaves holes on textureless
indoor walls (47.7% splat coverage), and assumes a pinhole camera model.
