# Group data, split and test

One loader for every camera type, one train / val / test split and one set of
metrics for the whole team, so that numbers from different branches and camera
heads can be put side by side.

| What | Where |
| --- | --- |
| Camera models (pinhole, fisheye, KB, UCM, EUCM) | `training/cameras.py` |
| Loader: TartanAir through any camera, DL3DV | `training/camera_dataset.py`, `dataset.name: tartanair_cameras` |
| The split | `config/splits/group_v1.yaml`, `training/splits.py` |
| The metrics | `erayzer_core/utils/metrics.py` |
| The test | `evaluation/group_test.py`, protocol `config/group_test_v1.yaml`, `slurm/group_test.sh` |
| Reading results | `evaluation/results.py` |
| Tests (CPU, fake data) | `tests/group/` |

## Cameras

A camera is a model, its parameters and its field of view across the image
width. The focal length follows from them. Pixel centres are at `x + 0.5` and
the principal point is at the image centre, as in `cam_info_to_plucker`.

| model | rho = r / f | parameters |
| --- | --- | --- |
| `pinhole` | tan θ | none |
| `fisheye` | θ (equidistant, TartanAir `lcam_fish`) | none |
| `kb` | θ (1 + k1 θ² + k2 θ⁴ + k3 θ⁶ + k4 θ⁸) | `k: [k1, k2, k3, k4]` (gsplat `radial_coeffs`) |
| `ucm` | sin θ / (α + (1 − α) cos θ) | `alpha` |
| `eucm` | sin θ / (α √(1 + (β − 1) sin² θ) + (1 − α) cos θ) | `alpha`, `beta` |

The (E)UCM laws are the ones on alex-developer, and KB is the one on
colin-tests. `Camera.from_focal(model, f / W, ...)` turns a predicted focal
length into a camera.

## Loader

`CameraTartanAirDataset` reads TartanAir trajectories and resamples every view
of a sample to one camera. The source is the 195 degree `lcam_fish`, which
contains every forward camera up to 195 degrees exactly. `cameras: native`
keeps the source camera instead: `lcam_fish` is a 195 degree fisheye and
`lcam_front` a 90 degree pinhole.

```yaml
dataset:
  name: tartanair_cameras
  data_path: /mnt/projects/p3dcv/anycam/data/tartanair   # the root; the split file picks environments
  camera_name: lcam_fish
  split_file: config/splits/group_v1.yaml                # default
  eval_split: val                                        # what split "eval" means
  cameras:
    mode: random                     # one random camera per sample
    models:
      pinhole: {weight: 0.25, fov_deg: [60, 120]}
      fisheye: {weight: 0.25, fov_deg: [120, 195]}
      ucm:     {weight: 0.25, fov_deg: [120, 195], alpha: [0.3, 0.9]}
      kb:      {weight: 0.25, fov_deg: [120, 195], k1: [-0.05, 0.05], k2: [-0.01, 0.01]}
      eucm:    {weight: 0.0,  fov_deg: [120, 195], alpha: [0.3, 0.9], beta: [0.5, 2.0]}
  # or a fixed list:   cameras: {mode: list, list: [{model: ucm, fov_deg: 160, alpha: 0.62}, ...]}
  # or every camera:   cameras: {mode: product, list: [...]}   (each sample once per camera)
```

Every parameter takes a number or a `[low, high]` range. Every sample has the
same fields, whatever the camera:

| field | content |
| --- | --- |
| `image`, `c2w`, `index` | as before |
| `fxfycxcy` [v, 4] | true normalised intrinsics |
| `data_mask` [v, 1, S, S] | 1 where the camera images the scene. Use it to mask the loss, because it hides the black corners |
| `camera_model`, `camera_params` [4], `camera_fov_deg` | the true camera (`training.cameras.camera_from_fields`) |
| `gt_radial_coeffs` [v, 4], `camera_family` | for the KB head of colin-tests (a KB fit for UCM and EUCM) |
| `sample_id`, `source`, `environment`, `trajectory`, `camera_id`, `frames` | strings for the report |

Training draws its cameras from the `random` module, which the data loader
seeds per worker. The val and test splits are deterministic: every trajectory
gives `windows_per_trajectory` fixed windows, and each camera is the same for
the same seed.

## Split (`config/splits/group_v1.yaml`)

| | TartanAir (by environment) | DL3DV (140 benchmark scenes) |
| --- | --- | --- |
| train | every other environment under the data root | 100 |
| val | HongKong, Office, ArchVizTinyHouseDay, ArchVizTinyHouseNight | 20 (`holdout.txt`) |
| test | AmericanDiner, DesertGasStation, JapaneseAlley, Restaurant | 20 (`test.txt`) |

The test environments combine both test sets used so far: Colin's
(AmericanDiner, DesertGasStation) and Alex's untouched holdout (JapaneseAlley,
Restaurant). The validation environments combine both held out sets. DL3DV
follows `scripts/prepare_dl3dv_train.py --holdout 20 --test 20 --seed 0`, the
split colin-tests already uses.

Checkpoints trained before this split have seen some of the test
environments. Every result row carries its `environment`, so score an old
checkpoint only where it is clean. A new split goes into a new file
(`group_v2.yaml`); never edit a released one.

## Metrics (`erayzer_core/utils/metrics.py`)

| metric | meaning |
| --- | --- |
| `psnr`, `ssim` | target views, on the pixels of the true camera (`data_mask`) |
| `psnr_full`, `ssim_full` | the whole frame |
| `lpips` | only if the `lpips` package is installed (the image has none) |
| `fov_err_deg` | \|predicted − true\| field of view across the width |
| `ray_err_deg`, `ray_err_median_deg` | angle between predicted and true ray per pixel. This works between any two models |
| `pred_coverage` | share of the true camera's pixels the predicted camera images |
| `focal_rel_err` | relative focal length error (meaningful within one model) |
| `RPA@5/15/30`, `AUC@30`, `rot_err_deg`, `trans_err_deg` | relative pose over all view pairs (E-RayZer protocol) |

## The test

`config/group_test_v1.yaml` resamples the TartanAir test trajectories to 19
known cameras: Alex's 15 benchmark cameras plus two KB and two EUCM lenses.
Every window is seen through every camera. The real `lcam_front` pinhole
frames and the DL3DV test scenes are added as their own sources. For ERayZer,
the inputs are views 0, 2, 4, 6 and 9, and the targets are views 1, 3, 5, 7
and 8.

```bash
sbatch --export=ALL,RUN=<run folder in checkpoints/runs> slurm/group_test.sh
sbatch --export=ALL,RUN=<run>,SPLIT=val,MAX_SAMPLES=50 slurm/group_test.sh     # quick look
```

or in Python, with any model:

```python
from evaluation import build_test_datasets, load_protocol, run_test

protocol = load_protocol("config/group_test_v1.yaml")
rows = run_test(my_predictor, build_test_datasets(protocol), "~/runs/group_test/mine", run_name="mine")
```

A predictor is a function `batch -> dict` that returns whatever it can:
`render` + `target_idx` (image metrics), `c2w` (pose), `camera_model` +
`fxfycxcy` + `camera_params` (camera). See `evaluation/adapters.py`.
`ERayZerPredictor` handles the pinhole head of main, the (E)UCM head of
alex-developer and the KB head of colin-tests.
`python -m evaluation.group_test --predictor ground_truth ...` must score
perfectly, which checks the pipeline.

Output in the run folder:

| file | content |
| --- | --- |
| `samples.csv`, `samples.jsonl` | one row per sample and camera: ids, true camera (`gt_model`, `fov_gt_deg`, `gt_alpha`, ...), predicted camera, every metric |
| `summary.md`, `summary.json` | means overall and per `gt_model`, `camera_id`, `environment`, `source` |
| `info.json` | protocol, checkpoint, and a `fingerprint` of the sample list. Runs with the same fingerprint were scored on the same samples |
| `images/` | target and render side by side |

## Reading results

```python
from evaluation.results import load_results, filter_rows, group_summary, compare_runs, format_table

rows = load_results("~/runs/group_test/mine")
wide = filter_rows(rows, gt_model=["ucm", "eucm"], fov_gt_deg=lambda f: f >= 160)
print(format_table(group_summary(wide, by=["camera_id"])))
print(format_table(compare_runs({"alex": dir_a, "colin": dir_b}, by="gt_model", metric="ray_err_deg")))
```

```bash
python -m evaluation.results summarize ~/runs/group_test/mine --by gt_model environment
python -m evaluation.results summarize ~/runs/group_test/mine --where gt_model=kb source=tartanair --by camera_id
python -m evaluation.results compare ~/runs/group_test/a ~/runs/group_test/b --by camera_id --metric fov_err_deg
```

`compare_runs` keeps only the samples that every run has, matched on
`sample_id`, so two runs are never compared on different samples.

## Tests

```bash
python -m pytest tests/group -q      # CPU, about 5 s, builds a fake TartanAir tree
```
