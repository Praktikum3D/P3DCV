# Fisheye Remapping and Black-Border Masking Evaluation

`slurm/eval_remapping.sh` and `slurm/eval_remapping_3d.sh` evaluate pretrained
`erayzer_multi.pt` on the TartanAir V2 fisheye subsets of `test_set_v1` under
four projection families (single-pinhole, partial rectification / stereographic,
cylindrical, multi-pinhole) and input corner Gaussian masking (`opacity_logit = -20`
outside the valid image circle).

## Running it

2D rendering and relative pose accuracy (all 160 fisheye scenes in `test_set_v1`):

```bash
sbatch ~/code/P3DCV/slurm/eval_remapping.sh
```

Depth and 3D point cloud evaluation (120 full-195 deg scenes, requires
`depth_lcam_fish.zip` for `AmericanDiner/Data_hard` and
`DesertGasStation/Data_hard`):

```bash
MODALITY=depth CAMERA=lcam_fish sbatch ~/code/P3DCV/slurm/download_tartanair.sh \
    AmericanDiner/Data_hard DesertGasStation/Data_hard
sbatch ~/code/P3DCV/slurm/eval_remapping_3d.sh
```

Each job takes about 12–15 minutes on one 24 GB GPU and writes tables, CSVs and
comparison figures to `~/runs/eval_remapping/` and `~/runs/eval_remapping_3d/`.

## Protocol

Each sample has 10 views. Inputs `[0, 2, 4, 6, 9]` build the 3D Gaussians and
held-out views `[1, 3, 5, 7, 8]` are rendered and scored.

- **2D / Pose:** masked and unmasked PSNR, SSIM, and RPA@5/15/30 on all 10 poses
  (excluding zero-baseline sibling pairs for multi-pinhole).
- **Depth:** median-scaled AbsRel, RMSE and delta < 1.25 against remapped
  TartanAir V2 radial depth (`pixelalign_xyz` and held-out `gsplat` RGB+ED).
- **3D Point Cloud:** trimmed Umeyama `Sim(3)` alignment of active Gaussians
  (`opacity > 0.05`) against the full 195 deg ground-truth 3D cloud (median
  Accuracy, Completeness, Chamfer distance, F-Score at 25 cm, outliers > 50 cm).

## Results (120 full-195 deg scenes: easy + medium + hard)

| Method | FoV | PSNR (m) | SSIM | RPA@15 | RPA@30 | Depth AbsRel | d<1.25 | Acc Med (m) | Comp Med (m) | Chamfer Med (m) | F@25cm | Out>50cm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Raw Fisheye (195 deg) | 100% | 17.65 | 0.568 | 16.8% | 43.7% | 0.485 | 36.8% | 1.423 | 0.609 | 1.016 | 19.3% | 69.1% |
| Raw Fisheye + Corner Mask | 100% | 17.90 | 0.555 | 16.8% | 43.7% | 0.485 | 36.8% | 0.829 | 0.659 | 0.744 | 23.0% | 59.8% |
| Single Pinhole (90 deg) | 24% | 22.05 | 0.751 | 58.7% | 82.8% | 0.296 | 63.2% | 2.945 | 1.083 | 2.014 | 29.2% | 47.9% |
| Single Pinhole (120 deg) | 41% | 19.64 | 0.664 | 30.1% | 64.2% | 0.402 | 48.3% | 1.633 | 0.541 | 1.087 | 26.7% | 54.7% |
| Single Pinhole (140 deg) | 54% | 18.65 | 0.629 | 13.8% | 51.2% | 0.452 | 41.6% | 1.316 | 0.526 | 0.921 | 24.8% | 58.3% |
| Partial Rect. (lam=0.75, 150 deg) | 65% | 19.42 | 0.658 | 32.4% | 70.0% | 0.396 | 48.3% | 0.855 | 0.410 | 0.633 | 29.9% | 51.8% |
| Stereographic (lam=0.5, 165 deg) | 82% | 19.41 | 0.655 | 37.1% | 73.4% | 0.398 | 46.4% | 0.926 | 0.431 | 0.678 | 27.6% | 55.4% |
| Stereographic + Corner Mask | 82% | 19.51 | 0.656 | 37.1% | 73.4% | 0.398 | 46.4% | 0.903 | 0.439 | 0.671 | 27.8% | 54.7% |
| Cylindrical (160 deg hFoV) | 58% | 19.20 | 0.648 | 33.9% | 63.2% | 0.401 | 44.3% | 0.903 | 0.631 | 0.767 | 25.8% | 54.2% |
| Multi-Pinhole (3x90 deg, +/-45 deg) | 64% | 17.05 | 0.574 | 22.9% | 54.5% | 0.399 | 46.5% | 1.319 | 0.533 | 0.926 | 25.8% | 57.8% |

## Main observations

- **2D / pose vs. 3D completeness:** Single Pinhole 90 deg achieves the best
  pose accuracy (58.7% RPA@15), novel-view PSNR (22.05 dB) and local depth
  (0.296 AbsRel), but discards 75.7% of the field of view and gets the worst
  full-scene 3D completeness (1.083 m) and Chamfer distance (2.014 m). Partial
  Rectification 150 deg (0.633 m) and Stereographic 165 deg + mask (0.671 m)
  perform best on full-scene 3D geometry.
- **Black-border masking:** Unmasked PSNR on 195 deg raw fisheye is inflated by
  +0.62 dB (up to +5.31 dB on `zoom06`). Setting `opacity_logit = -20` for
  pixels outside the image circle removes ~40% of active Gaussians (21.0% to
  12.5%), cuts median 3D accuracy error by 41.7% (1.423 m to 0.829 m) and
  reduces 3D Chamfer distance by 26.8%.
- **Zoomed cameras (`zoom06`, 40 scenes):** Remapping to a target FoV wider than
  the source camera introduces artificial black borders and drops RPA@15 from
  54.6% to 3.1%; target FoV should be clamped to the source FoV.

## Saved results and figures

Machine-readable summary tables for direct comparison with native camera-head
runs are in `results/remapping/`:

- `results/remapping/unified_benchmark_full195.json` (geometry + 2D/pose + depth + 3D)
- `results/remapping/summary_2d_pose.csv` and `summary_2d_pose.md`
- `results/remapping/summary_3d_depth.csv` and `summary_3d_depth.md`
- `results/remapping/local_geometry_metrics.json`

### Remapping families and 2D/pose Pareto trade-off

![Remapping families](../results/remapping/images/remapping_methods_strip.png)
![2D and pose Pareto](../results/remapping/images/chart_pareto_2d_pose.png)

### Qualitative held-out 3DGS renders (`AmericanDiner_P000`)

![Qualitative 3DGS renders](../results/remapping/images/qualitative_3dgs_renders.png)

### Black-border masking (2D rim and 3D point cloud impact)

![2D masking before and after](../results/remapping/images/masking_before_after_2d.png)
![3D geometry and masking summary](../results/remapping/images/chart_3d_depth_and_masking.png)
![Top-down 3D cloud AmericanDiner](../results/remapping/images/cloud_3d_bev_AmericanDiner.png)
![Depth maps AmericanDiner](../results/remapping/images/depth_comparison_AmericanDiner.png)

