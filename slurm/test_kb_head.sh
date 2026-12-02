#!/bin/bash
#SBATCH --job-name=test-kb-head
#SBATCH --partition=24g
#SBATCH --gres=gpu:1,ccc:86
#SBATCH --time=01:00:00
#SBATCH --output=/mnt/home/%u/runs/%x-%j.out
#SBATCH --error=/mnt/home/%u/runs/%x-%j.err

# [P3DCV-KB] Runs tests/kb_head (CPU and CUDA tests) on one GPU.
#
#   1. On the host: writes the sources of commit 063201a (erayzer_core/,
#      train.py) to $OUT_DIR/old_063201a with `git show` (read-only), for the
#      "pinhole unchanged" tests.
#   2. In the container: installs the gsplat fork (install_gsplat_fork in
#      common.sh, same wheel cache as slurm/test_gsplat_kb.sh) and pytest.
#   3. Runs pytest tests/kb_head and prints a summary: every test with its
#      outcome and skip reason, and the numbers from report.jsonl.
#
# Test 10 (step-0 equivalence) needs erayzer_multi.pt and the TartanAir sample
# archive at the paths of config/erayzer_train_tartanair.yaml; it is skipped
# with a message otherwise.
#
# Example:
#   sbatch slurm/test_kb_head.sh
#   cat ~/runs/test-kb-head-<jobid>.out
set -euo pipefail
source "${REPO_DIR:-/mnt/home/$USER/code/P3DCV}/slurm/common.sh"

if [[ "${1:-}" != "--inside" ]]; then
    OUT_DIR="${OUT_DIR:-/mnt/home/$USER/runs/test-kb-head-${SLURM_JOB_ID:-manual}}"
    WHEEL_CACHE="${WHEEL_CACHE:-/mnt/home/$USER/.cache/p3dcv-gsplat-kb}"
    mkdir -p "$OUT_DIR" "$WHEEL_CACHE"
    OLD_CODE="$OUT_DIR/old_063201a"
    if git -C "$REPO_DIR" rev-parse --verify --quiet 063201a^{commit} >/dev/null; then
        git -C "$REPO_DIR" ls-files erayzer_core train.py | while read -r f; do
            mkdir -p "$OLD_CODE/$(dirname "$f")"
            # files added after 063201a do not exist there
            git -C "$REPO_DIR" show "063201a:$f" > "$OLD_CODE/$f" 2>/dev/null || rm -f "$OLD_CODE/$f"
        done
        echo "063201a sources in $OLD_CODE"
    else
        echo "WARNING: commit 063201a not found in $REPO_DIR; the pinhole-unchanged tests will try git inside the container"
        OLD_CODE=""
    fi
    in_container bash -c "env REPO_DIR='$REPO_DIR' OUT_DIR='$OUT_DIR' WHEEL_CACHE='$WHEEL_CACHE' \
        KB_HEAD_OLD_CODE='$OLD_CODE' bash '$REPO_DIR/slurm/test_kb_head.sh' --inside"
    exit $?
fi

# ---------------------------------------------------------------- in container
cd "$REPO_DIR"
[[ -z "${KB_HEAD_OLD_CODE:-}" ]] && unset KB_HEAD_OLD_CODE
export KB_HEAD_REPORT="$OUT_DIR/report.jsonl"
rm -f "$KB_HEAD_REPORT"
nvidia-smi -L

echo "== 1/2 gsplat fork and pytest"
install_gsplat_fork
ensure_pytest "$OUT_DIR"

echo "== 2/2 pytest tests/kb_head"
set +e
python -m pytest tests/kb_head -v -rA -p no:cacheprovider 2>&1 | tee "$OUT_DIR/pytest.log"
STATUS=${PIPESTATUS[0]}
set -e

echo
echo "== summary"
python - "$OUT_DIR/pytest.log" "$KB_HEAD_REPORT" <<'EOF'
import json, re, sys
log, rep = sys.argv[1:3]
outcomes = {}
for line in open(log):
    m = re.match(r"^(PASSED|FAILED|SKIPPED|ERROR)\s+(\S+)(?:\s+-\s+(.*))?", line.strip())
    if m:
        outcomes.setdefault(m.group(1), []).append((m.group(2), m.group(3) or ""))
    m = re.match(r"^SKIPPED \[\d+\] (\S+): (.*)", line.strip())
    if m:
        outcomes.setdefault("SKIPPED", []).append((m.group(1), m.group(2)))
for kind in ["PASSED", "FAILED", "ERROR", "SKIPPED"]:
    items = outcomes.get(kind, [])
    print(f"{kind}: {len(items)}")
    for name, why in items:
        print(f"  {name}" + (f"  ({why})" if why and kind != "PASSED" else ""))
try:
    lines = [json.loads(l) for l in open(rep)]
except FileNotFoundError:
    lines = []
if lines:
    print("numbers (report.jsonl):")
for r in lines:
    name = r.pop("test")
    short = {k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()}
    print(f"  {name}: {short}")
EOF
tail -n 1 "$OUT_DIR/pytest.log"
exit "$STATUS"
