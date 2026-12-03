#!/bin/bash
#SBATCH --job-name=eval-test
#SBATCH --partition=24g
#SBATCH --gres=gpu:1,ccc:86
#SBATCH --time=08:00:00
#SBATCH --output=/mnt/home/%u/runs/%x-%j.out
#SBATCH --error=/mnt/home/%u/runs/%x-%j.err

# [P3DCV-TEST] Evaluate runs on the fixed test set, for slides and the report.
#
# 1. If $TEST_DIR has no index.csv yet, the test set is written ONCE
#    (scripts/export_test_scenes.py): the test split of
#    config/erayzer_train_kb_frozen_dl3dv.yaml, i.e. the TartanAir test
#    environments (AmericanDiner, DesertGasStation; fisheye + pinhole, 4 levels)
#    and the 20 DL3DV test scenes (same split as slurm/train_frozen_dl3dv.sh).
#    The notebook opens the same folders (TEST_SCENE).
# 2. scripts/evaluate_test.py evaluates every run in RUNS and, unless
#    BASELINE is empty, bare E-RayZer (erayzer_multi.pt, pinhole camera head).
#    Results: $OUT_DIR/summary.md, summary.csv, per_sample.csv, images/.
#
# Examples:
#   R=/mnt/projects/p3dcv/anycam/checkpoints/runs
#   sbatch --export=ALL,RUNS="curriculum=$R/kb-curriculum frozen=$R/kb-frozen-dl3dv" slurm/evaluate_test.sh
#   sbatch --export=ALL,RUNS="frozen10k=$R/kb-frozen-dl3dv/ckpt_0000000000010000.pt" slurm/evaluate_test.sh
#   sbatch --export=ALL,RUNS=,MAX_PER_SET=4 slurm/evaluate_test.sh     # write the test set + quick baseline only
# A run is NAME=PATH: a run folder (last.pt + its config.yaml) or one .pt of a run folder.
set -euo pipefail
source "${REPO_DIR:-/mnt/home/$USER/code/P3DCV}/slurm/common.sh"

if [[ "${1:-}" != "--inside" ]]; then
    TEST_DIR="${TEST_DIR:-$DATA_DIR/test_set_v1}"
    OUT_DIR="${OUT_DIR:-/mnt/home/$USER/runs/test_eval/$(date +%Y%m%d-%H%M)-${SLURM_JOB_ID:-local}}"
    BASELINE="${BASELINE-$PRETRAINED_DIR/erayzer_multi.pt}"
    WHEEL_CACHE="${WHEEL_CACHE:-/mnt/home/$USER/.cache/p3dcv-gsplat-kb}"
    DL3DV_ARCHIVE="${DL3DV_ARCHIVE:-$DATA_DIR/dl3dv/benchmark_fd96.zip}"
    DL3DV_DIR="/tmp/$USER-dl3dv-test-${SLURM_JOB_ID:-$$}"
    mkdir -p "$OUT_DIR" "$WHEEL_CACHE"
    trap 'rm -rf "$DL3DV_DIR"' EXIT
    in_container bash -c "env REPO_DIR='$REPO_DIR' TEST_DIR='$TEST_DIR' OUT_DIR='$OUT_DIR' BASELINE='$BASELINE' \
        RUNS='${RUNS:-}' MAX_PER_SET='${MAX_PER_SET:-0}' IMAGES='${IMAGES:-4}' WHEEL_CACHE='$WHEEL_CACHE' \
        DL3DV_ARCHIVE='$DL3DV_ARCHIVE' DL3DV_DIR='$DL3DV_DIR' PRETRAINED_DIR='$PRETRAINED_DIR' \
        bash '$REPO_DIR/slurm/evaluate_test.sh' --inside"
    exit $?
fi

# ---------------------------------------------------------------- in container
cd "$REPO_DIR"
nvidia-smi -L
echo "== 1/3 gsplat fork"
install_gsplat_fork

if [[ -f "$TEST_DIR/index.csv" ]]; then
    echo "== 2/3 test set: using $TEST_DIR ($(($(wc -l < "$TEST_DIR/index.csv") - 1)) samples)"
else
    echo "== 2/3 test set: writing $TEST_DIR (once)"
    mkdir -p "$DL3DV_DIR"
    python -m zipfile -e "$DL3DV_ARCHIVE" "$DL3DV_DIR"
    # same holdout / test counts and seed as slurm/train_frozen_dl3dv.sh
    python scripts/prepare_dl3dv_train.py "$DL3DV_DIR" --holdout 20 --test 20
    python scripts/export_test_scenes.py --config config/erayzer_train_kb_frozen_dl3dv.yaml --out "$TEST_DIR" \
        -s dataset.mix.dl3dv.train_manifest_path "$DL3DV_DIR/manifests/train.txt" \
        -s dataset.mix.dl3dv.eval_manifest_path "$DL3DV_DIR/manifests/holdout.txt" \
        -s dataset.mix.dl3dv.test_manifest_path "$DL3DV_DIR/manifests/test.txt"
    chmod -R a+rX "$TEST_DIR" || true
fi

echo "== 3/3 evaluation -> $OUT_DIR"
ARGS=(--test-dir "$TEST_DIR" --out "$OUT_DIR" --max-per-set "$MAX_PER_SET" --images "$IMAGES")
if [[ -n "$BASELINE" ]]; then ARGS+=(--baseline "$BASELINE"); fi
for run in $RUNS; do ARGS+=(--run "$run"); done
python scripts/evaluate_test.py "${ARGS[@]}" 2>&1 | tee "$OUT_DIR/eval.log"
exit "${PIPESTATUS[0]}"
