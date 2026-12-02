# Kannala-Brandt camera head

E-RayZer can predict a Kannala-Brandt (KB) camera per sequence instead of a
single pinhole focal length, so that one model handles pinhole and fisheye
images. It is switched on with `model.camera.model: kb`. With the default
`pinhole` the model behaves exactly as before: same module tree, same
initialisation, same outputs, same checkpoints and configs. Every changed place
in the code is marked with `[P3DCV-KB]`.

## The camera

For a ray at angle θ from the optical axis and azimuth φ:

```
ψ(θ) = θ + k1 θ³ + k2 θ⁵ + k3 θ⁷ + k4 θ⁹
u = cx + fx ψ(θ) cos φ,   v = cy + fy ψ(θ) sin φ          (pixels)
```

k = 0 is the equidistant fisheye. The head predicts one camera per sequence,
shared by all views, from 5 raw outputs `s, u1..u4`:

| Quantity | Formula |
|---|---|
| θₑ (angle at the middle of the right image edge, HFOV = 2θₑ) | `θ_min + (θ_max − θ_min)·sigmoid(s)`, 15° … 110° |
| k̃ᵢ (shape coefficients scaled to the edge) | `0.8·tanh(uᵢ)` |
| kᵢ (gsplat's `radial_coeffs`) | `k̃ᵢ / θₑ^(2i)` |
| ψ(θₑ) | `θₑ (1 + k̃1 + k̃2 + k̃3 + k̃4)` |
| f (normalised by the image width) | `0.5 / ψ(θₑ)`, see the safety floor below |
| fxfycxcy (normalised as in E-RayZer) | `[f, f·W/H, 0.5, 0.5]` |

Poses still come from the unchanged `rel_head`.

## Changes, file by file

### `erayzer_core/model/camera_head.py` (new)

Everything about the KB camera, in float32 with autocast disabled (θ⁹ is not
safe in bf16):

* `KBIntrinsicsHead`: `Linear(d, d) → SiLU → Linear(d, 5)`.
* `kb_from_raw` / `raw_from_kb`: the activations of the table above and their
  inverse (logit, atanh, clamped).
* `fit_kb_tilde`: least squares for k̃ in the basis `θ (θ/θₑ)^(2i)`, in float64.
* `prior_camera`: `pretrained_pinhole` reproduces the old head's f = 1.25.
  θₑ0 = atan(0.4) = 21.80°, and k̃0 = (4.826e-2, 2.799e-3, 1.585e-4, 1.271e-5)
  is fitted to tan up to the corner, 29.50°. That gives f = 1.25 and stays
  within 7.7e-6 px of the pinhole at 256 px. `equidistant` uses θₑ0 = 50° and k̃0 = 0.
* `init_head_to_prior`: the last layer's weight is 0 and its bias is
  `raw_from_kb(prior)`, so the head outputs exactly the prior at step 0.
* `kb_theta_at_radius`, `kb_theta_corner`, `kb_penalty_theta_hi`,
  `kb_monotone_penalty`: geometry and the monotonicity regulariser. They reuse
  `kb_psi`, `kb_dpsi` and `kb_theta_max` from `erayzer_core/utils/camera_utils.py`.
* `parse_camera_schedule` / `schedule_learn_mask`: the camera schedule.

### `erayzer_core/model/erayzer.py`

* **`PoseEstimator`, kb mode only:**
  * owns `kb_head`, plus non-persistent buffers for the prior;
  * `canonical_k_head` stays as a module, so old checkpoints load without
    unexpected keys, but it is not called in kb mode (`_canonical_f` returns a
    placeholder);
  * the head reads the mean of the camera tokens over the real views
    (`num_real_views`; padded copies are excluded);
  * the pose branch is unchanged, and the four fxfycxcy columns of `cam_info`
    are overwritten with the KB camera's values, so `get_cam_se3` is unchanged;
  * returns `(cam_info, kb_camera)`; pinhole mode returns exactly what it did before;
  * `init_kb_head_from_pinhole()` is the warm start: it copies
    `canonical_k_head[0]` into the head's first Linear, then applies
    `init_head_to_prior`;
  * camera schedule: in training mode, the outputs not in `learn` are replaced
    by the prior's raw value, a constant, before the activations. They get no
    gradient and the head's rows for them stay untouched. In eval mode the
    head's outputs are used as they are; held rows never trained, so they
    still give the prior.
* **`ERayZer`:**
  * reads `model.camera`;
  * in kb mode, `freeze_focal_steps` is ignored, with a warning when a schedule is set;
  * in kb mode, KB rays (`radial_coeffs`, `return_valid_mask=True`) are used for
    both `cam_info_to_plucker` calls, in float32 (`_kb_plucker`);
  * Plücker vectors of invalid rays are set to 0 before `input_pose_tokenizer`;
  * the input ray-valid mask is combined with the black-border mask for the
    Gaussian opacity masking (`result.input_mask`);
  * the target ray-valid mask is combined into `result.target_mask`, which stays
    None when every pixel is valid;
  * the renderer gets `camera_model="kb"` and the target views'
    `radial_coeffs`, in `forward` and in `render_images_video`;
  * new result keys: `radial_coeffs` [b·v, 4], `radial_coeffs_input`,
    `radial_coeffs_target`, `theta_e`, `k_tilde`, `camera_f`, `camera_raw`,
    and `camera_reg = {monotone, prior}`;
  * `kb_grad_routes` is a testing aid: it detaches the camera for the Plücker
    tokens, the placement or the render, so each gradient route can be checked
    on its own.

### `erayzer_core/model/utils_gaussian.py`

`Renderer.forward(..., camera_model="pinhole", radial_coeffs=None)` passes both
on to `render_opencv_cam_gsplat` for each batch element. The pinhole call is
unchanged. The deferred and the non-gsplat paths raise a clear error in kb mode.

### `erayzer_core/model/camera_metrics.py` (new)

Camera metrics for `evaluate.py`; see the Evaluation section.

### `train.py`

* **`build_model`:** after `load_state_dict`, calls
  `pose_predictor.init_kb_head_from_pinhole()` only when keys of
  `pose_predictor.kb_head` were missing from the checkpoint. Resuming a kb run
  keeps its head.
* **`compute_loss(..., step=0)`:** adds
  `mono_weight · monotone + prior_weight(step) · prior` when `result.camera_reg`
  exists. The prior weight decays linearly from start to end. It also returns
  `cam_mono` and `cam_prior`.
* **Logging:** every `print_every` steps in kb mode it prints the mean θₑ
  (degrees), f (pixels), k̃1..k̃4, `cam_mono` and `cam_prior`, and the same means
  per `camera_family` when the batch has one.

### `evaluate.py`

Per sample, next to PSNR and RPA, in `summary.csv`:
* `ray_err_deg`, `fov_err_deg`, `theta_e_deg`, `theta_e_gt_deg`, `f_px`, `k_tilde1..4`;
* averages per camera family, also in `metrics.txt`;
* ψ(θ) plots of the first 20 samples in `psi_plots/`, if matplotlib is available.

### `training/tartanair_dataset.py`

* **Fisheye intrinsics:** cameras whose name contains `fish` get their true
  intrinsics: equidistant, 195° FOV, f = W / fov_rad (293.80 px at 1000 px),
  cx = W/2, cy = H/2. They are scaled and normalised as before.
* **New keys:** `gt_radial_coeffs` (zeros, [v, 4]) and `camera_family`
  (0 = pinhole, 1 = kb).
* **Pinhole TartanAir cameras:** keep their intrinsics.

### `training/dl3dv_dataset.py`

New keys: `gt_radial_coeffs` (zeros) and `camera_family = 0`.

Both datasets' GT keys are for evaluation and logging only. The model reads
`image`, `mask` and `num_real_views` and nothing else.

### `training/mixed_dataset.py` (new) and `training/datasets.py`

* `MixedDataset` draws each sample's source by weight with a generator seeded
  by the index, so it is reproducible.
* `__len__` is the sum of the sources' lengths, and `update_iteration` is
  forwarded to every source.
* Keys and shapes are checked on the first sample of each source; a mismatch
  raises an error naming the keys.
* If some sources return `mask` and others do not, the others get an all-True mask.
* `dataset.name: mixed` reads `dataset.mix`: one entry per source, each with a
  `weight` and that source's dataset keys.

### Configs and scripts

* `config/erayzer_train_kb_tartanair.yaml`: the TartanAir config with
  `model.camera.model: kb`, the schedule, `camera_reg`,
  `freeze_focal_steps: 0` and its own `checkpoint_dir`.
* `config/erayzer_train_kb_mixed.yaml`: the same on `dataset.name: mixed`. The
  DL3DV paths are placeholders copied from `erayzer_train_dl3dv.yaml` and
  `erayzer_eval_dl3dv.yaml`.
* `slurm/train_tartanair.sh`: only a `CONFIG` variable was added; its default
  is the old config.
* `slurm/common.sh`: new functions `install_gsplat_fork`, the same build and
  wheel cache as `slurm/test_gsplat_kb.sh`, and `ensure_pytest`. Existing
  scripts do not call them and are unchanged.
* `slurm/smoke_kb.sh` and `scripts/smoke_kb.py`: 200 fwd/bwd passes of the kb
  config on the sample archive, then seconds per step and peak GPU memory.
* `slurm/test_kb_head.sh`: the tests, see below.

## Config keys and defaults

```yaml
model:
  camera:
    model: pinhole              # pinhole | kb
    theta_e_min_deg: 15
    theta_e_max_deg: 110
    k_tilde_bound: 0.8
    prior: pretrained_pinhole   # pretrained_pinhole | equidistant
    pretrained_f: 1.25
    equidistant_theta_e_deg: 50
training:
  camera_schedule:              # optional; absent = all five learned from step 0
    - {from_step: 0,    learn: []}
    - {from_step: 1000, learn: [theta_e]}
    - {from_step: 3000, learn: [theta_e, k1, k2]}
    - {from_step: 8000, learn: [theta_e, k1, k2, k3, k4]}
  camera_reg:
    mono_weight: 1.0
    mono_eps: 0.05
    prior_weight_start: 1.0e-2
    prior_weight_end: 1.0e-4
    prior_decay_steps: 15000    # linear from start to end
```

## Tests

`tests/kb_head/`. Shared helpers are in `kb_helpers.py`; it is not a
`conftest.py`, so that it does not clash with `tests/gsplat_kb/conftest.py`.

| File | Runs on | What |
|---|---|---|
| `test_camera_head_cpu.py` | CPU | Tests 1–6: activations, priors, fit, monotone penalty, schedule, init. Also that the kb configs load. |
| `test_mixed_dataset_cpu.py` | CPU | Test 7, and the `mixed` registration. |
| `test_pinhole_unchanged_cpu.py` | CPU | Test 8: `PoseEstimator` from `erayzer_train_tartanair.yaml` matches commit 063201a (module tree, parameters, outputs). Also the whole `ERayZer` forward and `compute_loss`, bit-identical to 063201a. |
| `test_kb_forward_cpu.py` | CPU | kb mode end to end with a differentiable stand-in renderer: result keys, ray masks, the three gradient routes, warm start and resume, the loss terms, bf16 autocast. |
| `test_camera_metrics_cpu.py` | CPU | The evaluation metrics. |
| `test_kb_model_cuda.py` | GPU | Tests 9–12 with our gsplat fork. |

CPU, on the Mac:

```bash
.venv.nosync/bin/python -m pytest tests/kb_head -v
```

The GPU tests skip without CUDA. On the cluster:

```bash
sbatch slurm/test_kb_head.sh      # all of tests/kb_head, summary at the end of ~/runs/test-kb-head-<jobid>.out
sbatch slurm/smoke_kb.sh          # 200 steps: seconds per step and peak GPU memory in ~/runs/smoke-kb-<jobid>.out
```

`test_kb_head.sh` writes the 063201a sources with `git show` on the host to
`$OUT_DIR/old_063201a`, installs the gsplat fork and pytest in the container,
runs pytest, and prints every test with its outcome, the skip reasons and the
numbers from `report.jsonl`.

## TartanAir fisheye convention

The repository did not say which camera model or principal point the fisheye
images use, so I checked the public TartanAir code. The `LinearSphere` model in
castacks/mvs_utils (`camera_models.py`, commit e5dc0f1, used by tartanairpy) is
equidistant:
* `r = θ · W / fov_rad`, so f = 1000 / 3.40339 = 293.80 px for 195°;
* the principal point is `W/2, H/2`, i.e. 500 for a 1000 px image;
* its pixel grid is `arange(W) + 0.5`, so pixel i is centred at i + 0.5.

That is the convention of `cam_info_to_plucker` (`x + 0.5`). So cx = cy = 500.0
here, which normalises to exactly 0.5, the value the head uses. The 499.5 of
the task description is the same point in an "integer centre" convention. The
image circle (radius f · 97.5° = 500 px) is then centred and touches the image
edges.

Not confirmed: the public examples page shows a double-sphere fisheye
(`fx = 300`, `alpha = 0.6`, `xi = -0.2`, 195°) as a customisation example.
Whether `lcam_fish` is LinearSphere was not stated anywhere I could read. Our
own `docs/datasets/tartanair.md` says "Linear Spherical". Checking that the
black border is a centred circle of radius 500 px on a few frames would settle it.

## Deviations from the task description, and why

* **Corner radius.** With f normalised by the width, the corner's normalised
  radius is `0.5·sqrt(1 + (H/W)²)/f`. The description has `(W/H)²`. The two are
  equal for our square images. `kb_theta_corner` uses H/W.
* **Range of the monotonicity penalty.** It covers `[0, max(θ_corner, θₑ)]`
  (`kb_penalty_theta_hi`) instead of `[0, θ_corner]`. When ψ(θₑ) ≤ 0 (a folded
  camera), f is huge and θ_corner collapses towards 0, so the penalty would
  vanish exactly when it is needed. For a valid camera θ_corner ≥ θₑ, so
  nothing changes.
* **Safety floor on f.** `f = 0.5 / max(ψ(θₑ), 0.01·θₑ)`. It is never active for
  a camera with ψ′ ≥ 0.01 on [0, θₑ]. It only keeps f finite and positive for
  folded cameras early in training.
* **The schedule only applies in training mode.** In eval mode the head is used
  as it is, so `evaluate.py` (which calls the model with `iter=0`) does not
  replace everything with the prior.

## Not verified here

This Mac has no GPU, so the following have not run:
* the real gsplat KB render inside the model;
* tests 9–12;
* the smoke run;
* `evaluate.py` end to end;
* the dataset changes on real data (no TartanAir or DL3DV here).

On the CPU, the kb forward pass, masks, gradient routes, bf16 steps and
metrics are tested with a stand-in renderer.
