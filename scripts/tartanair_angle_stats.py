"""[P3DCV-CURRICULUM] How much does the camera rotate in TartanAir? Helps to set
the curriculum's max_angle_deg. Needs only numpy (runs on the login node):

    python3 scripts/tartanair_angle_stats.py /mnt/projects/p3dcv/anycam/data/tartanair [--camera lcam_fish] [--views 10]

Per environment: rotation between consecutive frames (median, 90th percentile)
and, over every window of `views` consecutive frames, the largest rotation
between two of them: median, and the share of windows <= 5 / 15 / 30 degrees.
Same pose conversion as training/tartanair_dataset.py (rotation angles do not
depend on the NED -> OpenCV axis change).
"""
import argparse
import io
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np


def quat_to_rot(q):
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    x, y, z, w = q.T
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
        np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
        np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1),
    ], 1)


def angles(ra, rb):
    tr = np.einsum("nji,nji->n", ra, rb)
    return np.degrees(np.arccos(np.clip((tr - 1) / 2, -1, 1)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--camera", default="lcam_fish")
    ap.add_argument("--views", type=int, default=10)
    args = ap.parse_args()
    k = args.views
    for archive in sorted(Path(args.root).rglob(f"image_{args.camera}.zip")):
        step, window = [], []
        with zipfile.ZipFile(archive) as zf:
            poses = [n for n in zf.namelist() if Path(n).name.startswith("pose_") and n.endswith(".txt")]
            for name in poses:
                rot = quat_to_rot(np.loadtxt(io.BytesIO(zf.read(name))).reshape(-1, 7)[:, 3:7])
                step.extend(angles(rot[:-1], rot[1:]))
                for s in range(len(rot) - k + 1):
                    w = rot[s : s + k]
                    window.append(max(angles(np.repeat(w[i : i + 1], k, 0), w).max() for i in range(k)))
        step, window = np.array(step), np.array(window)
        env = archive.parent.parent.name
        if not len(window):
            print(f"{env:24s} no poses found")
            continue
        print(f"{env:24s} traj={len(poses):2d} step med={np.median(step):5.2f} p90={np.percentile(step, 90):5.2f} deg | "
              f"{k}-frame window max angle med={np.median(window):5.1f} deg, "
              f"<=5: {np.mean(window <= 5):4.0%}  <=15: {np.mean(window <= 15):4.0%}  <=30: {np.mean(window <= 30):4.0%}")


if __name__ == "__main__":
    main()
