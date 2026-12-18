#!/bin/bash
#SBATCH --job-name=group-test-kb
#SBATCH --partition=24g
#SBATCH --gres=gpu:1,ccc:86
#SBATCH --time=06:00:00
#SBATCH --output=/mnt/home/%u/runs/%x-%j.out
#SBATCH --error=/mnt/home/%u/runs/%x-%j.err

# [P3DCV-3DGEER] slurm/group_test.sh that installs the renderer of a KB-head checkpoint first:
# the gsplat KB fork (default) or, with GSPLAT_BUILD=geer, the public 3DGEER build
# (model.renderer: geer, e.g. kb-gt-reproj-3dgeer-kbgrad-v2; see slurm/install_gsplat_geer.sh).
#   sbatch --export=ALL,GSPLAT_BUILD=geer,RUN=kb-gt-reproj-3dgeer-kbgrad-v2 slurm/group_test_kb.sh
# Runs the group test (docs/group_benchmark.md) on one checkpoint of any branch.
#
#   sbatch --export=ALL,RUN=kb-frozen-dl3dv-enc slurm/group_test_kb.sh         # a folder in $RUNS_DIR
#   sbatch --export=ALL,CKPT=/path/last.pt,MODEL_CONFIG=/path/config.yaml slurm/group_test.sh
#   sbatch --export=ALL,CKPT=$PRETRAINED_DIR/erayzer_multi.pt,MODEL_CONFIG=config/erayzer_eval_dl3dv.yaml \
#       slurm/group_test.sh                                                     # bare E-RayZer
#
# SPLIT=val scores the validation split, MAX_SAMPLES limits the samples per source for a quick look,
# PROTOCOL selects another protocol file, EXTRA_ARGS is passed on to evaluation/group_test.py.
# The DL3DV source is unpacked to the node and split with the group rule (--holdout 20 --test 20).
set -euo pipefail
source "${REPO_DIR:-/mnt/home/$USER/code/P3DCV}/slurm/common.sh"

PROTOCOL="${PROTOCOL:-config/group_test_v1.yaml}"
SPLIT="${SPLIT:-test}"
if [[ -n "${RUN:-}" ]]; then
    CKPT="${CKPT:-$(ls -t "$RUNS_DIR/$RUN"/*.pt | head -n 1)}"
    MODEL_CONFIG="${MODEL_CONFIG:-$RUNS_DIR/$RUN/config.yaml}"
fi
: "${CKPT:?set RUN or CKPT}"
: "${MODEL_CONFIG:?set RUN or MODEL_CONFIG}"
NAME="${RUN_NAME:-${RUN:-$(basename "$CKPT" .pt)}}"
OUT_DIR="${OUT_DIR:-/mnt/home/$USER/runs/group_test/$NAME-$SPLIT-$SLURM_JOB_ID}"

WORK_DIR="/tmp/$USER-group-test-$SLURM_JOB_ID"
trap 'rm -rf "$WORK_DIR"' EXIT
mkdir -p "$WORK_DIR"
in_container python -m zipfile -e "$DATA_DIR/dl3dv/benchmark_fd96.zip" "$WORK_DIR/dl3dv"
in_container python "$REPO_DIR/scripts/prepare_dl3dv_train.py" "$WORK_DIR/dl3dv" --holdout 20 --test 20 --seed 0
DL3DV_MANIFEST="$WORK_DIR/dl3dv/manifests/$([[ "$SPLIT" == val ]] && echo holdout || echo test).txt"

echo "checkpoint $CKPT"
echo "config     $MODEL_CONFIG"
echo "split      $SPLIT -> $OUT_DIR"
export WHEEL_CACHE="${WHEEL_CACHE:-/mnt/home/$USER/.cache/p3dcv-gsplat-kb}"
mkdir -p "$WHEEL_CACHE"
in_container bash -c "cd '$REPO_DIR' && export WHEEL_CACHE='$WHEEL_CACHE' && source slurm/common.sh && if [[ '${GSPLAT_BUILD:-kb}' == geer ]]; then source slurm/install_gsplat_geer.sh && install_gsplat_geer; else install_gsplat_fork; fi && python -m evaluation.group_test \
    --protocol '$PROTOCOL' --split '$SPLIT' \
    --model-config '$MODEL_CONFIG' --checkpoint '$CKPT' \
    --out-dir '$OUT_DIR' --run-name '$NAME' \
    -s sources.dl3dv.${SPLIT}_manifest '$DL3DV_MANIFEST' \
    ${MAX_SAMPLES:+--max-samples $MAX_SAMPLES} ${EXTRA_ARGS:-}"

cat "$OUT_DIR/summary.md"
