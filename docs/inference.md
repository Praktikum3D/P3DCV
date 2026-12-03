# Inference

Two jobs run the pretrained model without any training. Both need an RTX 30xx
or newer.

## Headless run

```bash
# one trajectory of the TartanAir sample
sbatch ~/code/P3DCV/slurm/infer.sh

# your own images, a folder with about 10 views of one scene
sbatch ~/code/P3DCV/slurm/infer.sh --images /mnt/home/$USER/my_scene

# another trajectory with every third frame
sbatch ~/code/P3DCV/slurm/infer.sh \
    --archive /mnt/projects/p3dcv/anycam/data/tartanair/ArchVizTinyHouseNight/Data_hard/image_lcam_fish.zip \
    --trajectory P005 --stride 3
```

`CKPT` selects another checkpoint. The job takes about three minutes and
writes to `~/runs/inference/<timestamp>/`.

| File | Content |
| --- | --- |
| `pred_view_00.png` and following | Rendered views |
| `point_cloud.glb` | Predicted Gaussians as a point cloud with the cameras |
| `render_video.mp4` | A camera path through the reconstruction |

## What the model does with the input

* It takes 10 views, 5 as input and 5 as targets to render.
* Every image is cropped to its central square and resized to 256 x 256.
* Poses and intrinsics are not read from the data. The model estimates them
  and can only express a pinhole camera. Fisheye input runs, but the model
  cannot describe its camera correctly. This is the gap the project is about.

Loading a checkpoint prints `Unexpected keys: 32`. These are weights in the
file that the released model code does not use.

## Interactive demo

```bash
sbatch ~/code/P3DCV/slurm/demo.sh
cat ~/runs/demo-*.out      # wait for the URL
scancel <job-id>           # when you are done
```

Open the URL in a browser while connected to the VPN and upload images of one
scene. The job stops after two hours. Never start the demo with the `--share`
option of Gradio, because that would publish a service from inside the
cluster on the internet.

## GPU requirements

The model runs in bf16 through xformers, which needs CUDA compute capability
8.0 or higher. On this cluster these are the RTX 3090, RTX A5000 and RTX 4090
in `24g` and the H200 nodes. The job scripts request them with
`--gres=gpu:1,ccc:86`. On an RTX 2080 Ti the model fails with
`bf16 is only supported on A100+ GPUs`.

## Trained runs on unseen views (notebook)

`notebooks/infer_unseen_views.ipynb` tests a training run (also a KB one) on a
folder of images of one scene: held-out renders with PSNR (inputs 0, 2, 4, 6, 9,
held out 1, 3, 5, 7, 8), renders at all 10 predicted cameras, the predicted
camera and the interactive splat viewer. Set `RUN_DIR`, `CKPT` and
`IMAGES_DIR` in the first cell. Start Jupyter with

```bash
sbatch ~/code/P3DCV/slurm/jupyter_kb.sh   # like jupyter.sh, plus the gsplat fork for KB cameras
cat ~/runs/jupyter-kb-*.out               # the URL
```
