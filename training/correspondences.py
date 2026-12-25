"""[P3DCV-PLUCKER] Pixel correspondences between the views of a sample, for the Plücker losses.

The Plücker losses (training/geometry_losses.py) need to know which pixels of two views see the
same 3D point. Plücker rays alone cannot tell: the reciprocal product of two rays is zero for every
pair of rays that meet, so for one pixel in view A every pixel on its epipolar curve in view B
passes. The correspondence has to come from the image content, here from a feature matcher run on
the final (already resampled) views, so no coordinate mapping through the camera remap is needed.

Matchers (`correspondences.matcher`):
  * ``sift``: OpenCV SIFT on the 256 px views, ratio test + mutual nearest neighbour, inside the
    data mask (no keypoints on the black fisheye rim). Runs online in the dataloader workers.
  * ``none``: empty fields (the losses then contribute 0), e.g. to measure the loader overhead.
  A precomputed matcher (RoMa, DINOv2-based and sub-pixel) can be added as another backend that
  reads a cache; the batch fields stay the same.

Batch fields (fixed shapes, so every source of a MixedDataset agrees):
  * ``corr_pairs`` [P, 2] long: view indices (a, b) of each pair, a < b
  * ``corr_uv``    [P, N, 4] float: (u_a, v_a, u_b, v_b) in pixels, pixel (i, j) has its centre at
    (j + 0.5, i + 0.5), the convention of cam_info_to_plucker and gsplat
  * ``corr_w``     [P, N] float: weight of each match, 0 for padding
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch

DEFAULTS = {
    "matcher": "sift",
    "pair_offsets": [1, 2],   # pairs (i, i + o) for these offsets
    "max_matches": 128,       # N, matches kept per pair (the best ratios)
    "ratio": 0.8,             # Lowe ratio test
    "mutual": True,
    "n_features": 512,        # SIFT nfeatures, the strongest kept (0 = all: ~1600 on 256 px, 10x slower matching)
    "contrast_threshold": 0.02,
    "mask_erode_px": 3,       # keep keypoints this far from the data mask border
}


def view_pairs(num_views: int, offsets: Sequence[int]) -> List[Tuple[int, int]]:
    pairs = []
    for o in sorted({int(x) for x in offsets if int(x) > 0}):
        pairs += [(i, i + o) for i in range(num_views - o)]
    return pairs


class _Sift:
    def __init__(self, cfg: Mapping[str, Any]) -> None:
        import cv2

        cv2.setNumThreads(0)  # one thread per dataloader worker
        self.cv2 = cv2
        self.sift = cv2.SIFT_create(
            nfeatures=int(cfg["n_features"]), contrastThreshold=float(cfg["contrast_threshold"])
        )
        self.matcher = cv2.BFMatcher(cv2.NORM_L2)
        self.ratio = float(cfg["ratio"])
        self.mutual = bool(cfg["mutual"])
        self.erode = int(cfg["mask_erode_px"])

    def detect(self, image: torch.Tensor, mask: Optional[torch.Tensor]):
        """image [3, H, W] in [0, 1], mask [1, H, W] or None -> (xy [K, 2] float32, desc [K, 128])."""
        cv2 = self.cv2
        gray = (image.float().mean(0).clamp(0, 1) * 255.0).round().to(torch.uint8).numpy()
        m = None
        if mask is not None:
            m = (mask[0] > 0.5).numpy().astype(np.uint8) * 255
            if self.erode > 0:
                m = cv2.erode(m, np.ones((2 * self.erode + 1,) * 2, np.uint8))
        kps, desc = self.sift.detectAndCompute(gray, m)
        if desc is None or len(kps) == 0:
            return np.zeros((0, 2), np.float32), np.zeros((0, 128), np.float32)
        return np.array([k.pt for k in kps], np.float32), desc.astype(np.float32)

    def match(self, da: np.ndarray, db: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """-> (idx_a, idx_b, ratio) of the accepted matches."""
        empty = (np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0, np.float32))
        if len(da) < 2 or len(db) < 2:
            return empty
        knn = self.matcher.knnMatch(da, db, k=2)
        ia, ib, r = [], [], []
        for pair in knn:
            if len(pair) < 2:
                continue
            m, n = pair
            ratio = m.distance / max(n.distance, 1e-6)
            if ratio < self.ratio:
                ia.append(m.queryIdx), ib.append(m.trainIdx), r.append(ratio)
        if not ia:
            return empty
        ia, ib, r = np.array(ia), np.array(ib), np.array(r, np.float32)
        if self.mutual:
            back = self.matcher.match(db, da)
            nn_ba = np.full(len(db), -1, np.int64)
            for m in back:
                nn_ba[m.queryIdx] = m.trainIdx
            keep = nn_ba[ib] == ia
            ia, ib, r = ia[keep], ib[keep], r[keep]
        return ia, ib, r


class CorrespondenceBuilder:
    """Adds the corr_* fields to a sample (see the module docstring)."""

    def __init__(self, cfg: Optional[Mapping[str, Any]]) -> None:
        self.cfg = {**DEFAULTS, **dict(cfg or {})}
        self.kind = str(self.cfg["matcher"]).lower()
        if self.kind not in ("sift", "none"):
            raise ValueError(f"correspondences.matcher must be sift or none, got {self.kind!r}")
        self.n = int(self.cfg["max_matches"])
        self._sift: Optional[_Sift] = None  # built lazily inside each worker

    def __call__(self, sample: Dict[str, Any]) -> Dict[str, Any]:
        images = sample["image"]                      # [v, 3, H, W] in [0, 1]
        v = images.shape[0]
        pairs = view_pairs(v, self.cfg["pair_offsets"])
        uv = torch.zeros(len(pairs), self.n, 4)
        w = torch.zeros(len(pairs), self.n)
        if self.kind == "sift" and pairs:
            if self._sift is None:
                self._sift = _Sift(self.cfg)
            mask = sample.get("data_mask")
            feats = [self._sift.detect(images[i], None if mask is None else mask[i]) for i in range(v)]
            for p, (a, b) in enumerate(pairs):
                ia, ib, r = self._sift.match(feats[a][1], feats[b][1])
                if len(ia) == 0:
                    continue
                order = np.argsort(r)[: self.n]
                k = len(order)
                # OpenCV keypoints have the pixel centre at integer coordinates -> + 0.5
                uv[p, :k, :2] = torch.from_numpy(feats[a][0][ia[order]] + 0.5)
                uv[p, :k, 2:] = torch.from_numpy(feats[b][0][ib[order]] + 0.5)
                # confidence: 1 at ratio 0, 0 at the ratio threshold
                w[p, :k] = torch.from_numpy(1.0 - r[order] / float(self.cfg["ratio"])).clamp_min(1e-3)
        sample["corr_pairs"] = torch.tensor(pairs, dtype=torch.long).reshape(-1, 2)
        sample["corr_uv"] = uv
        sample["corr_w"] = w
        return sample
