"""[P3DCV-VIDEO] Turn videos (YouTube URLs or local files) into frame zips for VideoFramesDataset.

    python scripts/prepare_video_frames.py videos.txt OUT_DIR [--fps 5] [--size 320] [--clip-frames 300]

videos.txt: one entry per line, ``<url or path> [name] [camera json]``, ``#`` comments, e.g.

    https://www.youtube.com/watch?v=XXXX  gopro_walk_tokyo  {"model": "kb", "fov_deg": 150}
    /data/raw/fpv_forest.mp4               fpv_forest

For every video: download with yt-dlp (URLs only, at most --max-height pixels, video only),
decode with ffmpeg at --fps, resize the shorter side to --size, then cut into clips:
  * a scene cut (large mean frame difference) ends a clip,
  * near-static frames (mean difference below --static-thresh) are dropped, so every kept pair of
    consecutive frames has some camera motion,
  * clips shorter than --min-clip-frames are dropped, longer ones are split at --clip-frames.
Each clip is written as OUT_DIR/<name>/clip_XXX.zip (JPEG frames 00000.jpg, ...), with
<name>/clip_XXX.camera.json when a camera is given. The downloaded video is deleted afterwards
unless --keep-video. A manifest OUT_DIR/manifest.csv lists name, source, clips and frames.

Needs ffmpeg (or the imageio-ffmpeg binary) and, for URLs, yt-dlp. Respect the videos' licences:
use them for research training only and do not redistribute the frames.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from typing import List, Optional, Tuple

import numpy as np
from PIL import Image


def ffmpeg_exe() -> str:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as exc:  # pragma: no cover
        raise SystemExit("ffmpeg not found (install ffmpeg or imageio-ffmpeg)") from exc


def parse_list(path: str) -> List[Tuple[str, str, Optional[dict]]]:
    out = []
    for line in open(path):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        cam = None
        if "{" in line:
            line, cam_txt = line[: line.index("{")].strip(), line[line.index("{"):]
            cam = json.loads(cam_txt)
        parts = line.split()
        src = parts[0]
        name = parts[1] if len(parts) > 1 else re.sub(r"[^A-Za-z0-9_-]+", "_", os.path.basename(src))[-40:]
        out.append((src, name, cam))
    return out


def download(url: str, workdir: str, max_height: int) -> str:
    exe = shutil.which("yt-dlp")
    if exe is None:
        raise SystemExit("yt-dlp not found: pip install yt-dlp (or download the videos elsewhere and list the files)")
    template = os.path.join(workdir, "video.%(ext)s")
    subprocess.run(
        [exe, "-f", f"bv*[height<={max_height}][ext=mp4]/bv*[height<={max_height}]", "--no-playlist", "-o", template, url],
        check=True,
    )
    files = [f for f in os.listdir(workdir) if f.startswith("video.")]
    if not files:
        raise RuntimeError(f"yt-dlp wrote nothing for {url}")
    return os.path.join(workdir, files[0])


def decode(video: str, fps: float, size: int):
    """Yields uint8 frames [H, W, 3] (shorter side = size) at fps."""
    probe = subprocess.run(
        [ffmpeg_exe(), "-i", video], stderr=subprocess.PIPE, stdout=subprocess.PIPE, text=True
    ).stderr
    m = re.search(r"(\d{2,5})x(\d{2,5})", probe.split("Video:")[1] if "Video:" in probe else probe)
    if not m:
        raise RuntimeError(f"cannot read the resolution of {video}")
    w, h = int(m.group(1)), int(m.group(2))
    if w <= h:
        ow, oh = size, int(round(h * size / w / 2) * 2)
    else:
        ow, oh = int(round(w * size / h / 2) * 2), size
    cmd = [ffmpeg_exe(), "-loglevel", "error", "-i", video, "-vf", f"fps={fps},scale={ow}:{oh}:flags=area",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    n = ow * oh * 3
    while True:
        buf = proc.stdout.read(n)
        if len(buf) < n:
            break
        yield np.frombuffer(buf, np.uint8).reshape(oh, ow, 3)
    proc.wait()


def split_clips(frames, static_thresh: float, cut_thresh: float, min_len: int, max_len: int):
    """Yields lists of frames (see the module docstring)."""
    clip: List[np.ndarray] = []
    last_small = None
    for f in frames:
        small = np.asarray(Image.fromarray(f).resize((64, 64), Image.BILINEAR), np.float32) / 255.0
        if last_small is not None:
            diff = float(np.abs(small - last_small).mean())
            if diff > cut_thresh:            # scene cut
                if len(clip) >= min_len:
                    yield clip
                clip = []
            elif diff < static_thresh:       # (almost) no motion: skip this frame
                continue
        clip.append(f)
        last_small = small
        if len(clip) >= max_len:
            yield clip
            clip, last_small = [], None
    if len(clip) >= min_len:
        yield clip


def write_zip(path: str, frames: List[np.ndarray], quality: int) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_STORED) as zf:
        for i, f in enumerate(frames):
            buf = io.BytesIO()
            Image.fromarray(f).save(buf, format="JPEG", quality=quality)
            zf.writestr(f"{i:05d}.jpg", buf.getvalue())
    os.replace(tmp, path)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("list"), ap.add_argument("out_dir")
    ap.add_argument("--fps", type=float, default=5.0)
    ap.add_argument("--size", type=int, default=320, help="shorter side of the stored frames")
    ap.add_argument("--clip-frames", type=int, default=300)
    ap.add_argument("--min-clip-frames", type=int, default=60)
    ap.add_argument("--static-thresh", type=float, default=0.004)
    ap.add_argument("--cut-thresh", type=float, default=0.12)
    ap.add_argument("--max-height", type=int, default=720)
    ap.add_argument("--quality", type=int, default=92)
    ap.add_argument("--keep-video", action="store_true")
    args = ap.parse_args(argv)

    os.makedirs(args.out_dir, exist_ok=True)
    manifest = os.path.join(args.out_dir, "manifest.csv")
    new = not os.path.exists(manifest)
    with open(manifest, "a", newline="") as fh:
        writer = csv.writer(fh)
        if new:
            writer.writerow(["name", "source", "clips", "frames"])
        for src, name, cam in parse_list(args.list):
            if os.path.isdir(os.path.join(args.out_dir, name)):
                print(f"skip {name}: already prepared")
                continue
            with tempfile.TemporaryDirectory() as work:
                video = download(src, work, args.max_height) if re.match(r"https?://", src) else src
                n_clips = n_frames = 0
                for clip in split_clips(decode(video, args.fps, args.size), args.static_thresh, args.cut_thresh,
                                        args.min_clip_frames, args.clip_frames):
                    base = os.path.join(args.out_dir, name, f"clip_{n_clips:03d}")
                    write_zip(base + ".zip", clip, args.quality)
                    if cam is not None:
                        with open(base + ".camera.json", "w") as cf:
                            json.dump(cam, cf)
                    n_clips += 1
                    n_frames += len(clip)
                if args.keep_video and video != src:
                    shutil.copy(video, os.path.join(args.out_dir, name, os.path.basename(video)))
            writer.writerow([name, src, n_clips, n_frames])
            fh.flush()
            print(f"{name}: {n_clips} clips, {n_frames} frames")
    return 0


if __name__ == "__main__":
    sys.exit(main())
