"""[P3DCV-KB] Smoke run of train.py: runs train.main() with the given arguments
and prints seconds per fwd/bwd pass and the peak GPU memory at the end.

    python scripts/smoke_kb.py --config config/erayzer_train_kb_tartanair.yaml -s training.max_fwdbwd_passes 200 ...

Seconds per step are the median time between consecutive calls of
train.compute_loss (one per fwd/bwd pass), so data loading and the backward
pass are included and the start-up is not.
"""

import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402

import train  # noqa: E402


def main() -> None:
    stamps = []
    values = []
    original = train.compute_loss

    def timed_compute_loss(*args, **kwargs):
        metrics = original(*args, **kwargs)
        stamps.append(time.time())
        values.append(float(metrics.loss.detach()))
        return metrics

    train.compute_loss = timed_compute_loss
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    sys.argv = ["train.py", *sys.argv[1:]]
    start = time.time()
    train.main()
    total = time.time() - start

    steps = len(stamps)
    diffs = [b - a for a, b in zip(stamps, stamps[1:])]
    print("== smoke summary")
    print(f"fwd/bwd passes: {steps}, wall time: {total:.1f} s")
    if diffs:
        print(f"seconds per step: median {statistics.median(diffs):.3f}, mean {statistics.mean(diffs):.3f}")
    if values:
        finite = all(v == v and abs(v) != float("inf") for v in values)
        print(f"loss: first {values[0]:.5f}, last {values[-1]:.5f}, all finite: {finite}")
    if torch.cuda.is_available():
        print(f"peak GPU memory: {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB allocated, "
              f"{torch.cuda.max_memory_reserved() / 2**30:.2f} GiB reserved")


if __name__ == "__main__":
    main()
