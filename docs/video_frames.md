# Unannotated real videos as training data (branch colin-more-fisheye-data)

E-RayZer trains from images alone, so any real video with camera motion can be training data:
GoPro POV walks, FPV drone flights, action-cam and fisheye footage from YouTube. These add real
wide-angle lenses (and real image statistics) that the TartanAir augmentation does not have.

## Pipeline

1. List the videos in a text file (`<url or file> [name] [camera json]`), see
   `scripts/prepare_video_frames.py`. A camera json is optional (e.g. a known GoPro mode).
2. `python scripts/prepare_video_frames.py videos.txt /mnt/projects/p3dcv/anycam/data/video_frames`
   downloads (yt-dlp, <= 720p, video only), decodes at 5 fps, resizes the shorter side to 320,
   drops near-static frames, cuts at scene changes and writes one zip per clip of <= 300 frames.
   The video file is deleted afterwards. ~1 zip per minute of footage, ~25 KB per frame:
   100 videos x 10 min ~ 3k clips files and ~7 GB, far under the quotas (250 GB, 100k files).
3. `training/video_frames_dataset.py` (`dataset.name: video_frames`) reads the clips: centre crop,
   256 px, data mask = black regions touching the border (fisheye corners), 10 evenly spaced
   frames from a 9-45 frame window. No GT: camera fields NaN (`has_gt_camera = 0`) unless a
   camera json exists, `has_gt_pose = 0`, identity c2w.
4. `config/erayzer_train_kb_video.yaml`: kb-group-full + the video source (weight 0.2).
   Training uses the photometric loss on it like on every source; W&B `camera/unknown/theta_e_deg`
   shows which FOV the model predicts for the real videos.

Video sources are skipped by validation unless `val_sequences` holds out clips (PSNR only).
Licences: research training only, never redistribute the frames.

Tests: `python -m pytest tests/test_video_frames.py -q`.
