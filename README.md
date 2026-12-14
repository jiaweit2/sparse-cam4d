# SparseCam4D: Spatio-Temporally Consistent 4D Reconstruction from Sparse Cameras

### [Project page](https://inspatio.github.io/sparse-cam4d/) | [Paper](https://arxiv.org/abs/2603.26481)

> **[SparseCam4D: Spatio-Temporally Consistent 4D Reconstruction from Sparse Cameras](https://arxiv.org/abs/2603.26481v1)**,
> Weihong Pan, Xiaoyu Zhang, Zhuang Zhang, Zhichao Ye, Nan Wang, Haomin Liu, Guofeng Zhang
> **Zhejiang University**, **Inspatio Research**
> **CVPR 2026**

This fork of [SparseCam4D](https://github.com/inspatio/sparse-cam4d) uses
[FrameCrafter](https://github.com/szqwu/FrameCrafter) for novel views from your own videos.
It trains **one native 4D Gaussian scene with SparseCam4D's distortion fields**, not separate splats per frame.

## Train from videos (Ubuntu, one RTX 4090)

Put **one synchronized video per fixed camera** directly in a folder, for example
`/data/take01/00-left.mp4`, `01-center.mp4`, `02-right.mp4`. Use 3–6 views
(start with 3–4), with substantial overlap, ordered along the rig by **filename**
(lexicographic, so zero-pad numbers). No camera files, masks, frames, point clouds,
benchmark data or YAML edits are needed.

```bash
git clone --branch jiaweit2-sparsecam4d-with-framecrafter https://github.com/jiaweit2/sparse-cam4d.git
cd sparse-cam4d
python3 run.py /data/take01
```

The final trained checkpoint is **`output/take01/model/chkpnt30000.pth`**.
The wrapper never edits the recordings. It requires a **new** output directory
outside the input; use `--output /data/runs/take01-v2` to choose another.
Run from a writable Git clone (not a ZIP), with no spaces in the *checkout*
path. Video and output paths may contain spaces; quote them.

**Host requirements.** Use x86-64 Ubuntu 22.04 or 24.04 with a working
NVIDIA driver for CUDA 12.4 (550.54.15 or newer recommended; check `nvidia-smi`),
a free 24 GB GPU, and enough system RAM for Wan CPU offload (plan for 96 GB or
more). Budget **at least 130 GB free** for the environment, caches and about
88 GB of model files, plus space for the images and checkpoints. On a minimal
host, an administrator may need to run:

```bash
sudo apt-get update
sudo apt-get install git python3 python3-venv build-essential ca-certificates
```

No preinstalled CUDA toolkit, Conda, FFmpeg CLI or COLMAP is required. The
wrapper does not run `sudo` or change the driver. First run needs internet
access to GitHub, PyPI, NVIDIA, Hugging Face and PyTorch's download host.
The selected repositories are public; if your network requires authenticated
Hub access, configure it externally, not in the repo. Review the original
project and weight licenses, including [VGGT's noncommercial terms](https://huggingface.co/facebook/VGGT-1B).

**Recording requirements.** Use the same constant frame rate, start, frame
count and displayed resolution, square pixels, and at least two frames.
MP4, MOV, MKV, AVI, M4V and WebM containers with one decodable video stream
are supported. Keep cameras, zoom and focus fixed; avoid fisheye distortion,
digital stabilization and a blurry first frame. The wrapper checks decoded
timing and dimensions, **not** whether the action is in sync. Trim or
synchronize recordings before running. It will not guess offsets, drop
frames to match the shortest clip, or switch generators on failure.

```bash
# Optional: CPU decode/timing check only. No scene, CUDA or weights.
python3 run.py /data/take01 --check-input

# Try a shorter sequence first; this still trains for 30,000 iterations.
python3 run.py /data/take01 --frames 12 --steps 15 --output output/short-take
```

By default the wrapper processes **all frames**, with `--views-per-gap 1`
and `--steps 50`. FrameCrafter runs once per virtual camera per timestamp:
three cameras and 222 frames require 444 generations. This can be very slow
on one card. `--frames` selects an exact prefix, not a sampling interval.
Use short takes first: more frames also increase training memory and disk use.

### What runs automatically

1. Bootstrap a private Python 3.11 environment and PyAV decoder, validate and
   extract the videos. Install the [locked Linux dependencies](preprocess/video.lock),
   initialize only VGGT and FrameCrafter at their Git pins, verify local NVIDIA
   compiler/runtime/header archives by SHA-256, and build `simple-knn` and the
   project's JIT rasterizer. Existing installs and downloads are reused.
   `.sparsecam4d/` holds the local environment, toolkit, extension cache and
   model files; uv and Torch also use their normal user caches.
2. Fetch the official VGGT, [FrameCrafter adapter](https://huggingface.co/szqwu/FrameCrafter),
   Wan2.1 I2V 14B 480P weights, T5 tokenizer and AlexNet perceptual-loss weights.
   VGGT calibrates the fixed rig from the first synchronized images and
   unprojects high-confidence depths into `vggt.ply`. This avoids a second
   pose estimate from generated images. Calibration quality depends on overlap.
3. Interpolate camera centers, rotations and intrinsics between neighbors.
   FrameCrafter uses all simultaneous real views, one target at a time at
   832×480, with `vram_limit=22`. Images are fitted without cropping, padded
   only for inference, then unpadded for training. Portrait video keeps the
   entire subject but uses fewer pixels. Original RGB anchors are preserved.
4. Write `capture.json`, `images/`, `preprocess/time_*/diffusion/`,
   `sfm_transforms_extend.json` and `train.yaml` under the scene directory.
   Run `train.py` with pose optimization and real/generated supervision.
   VGGT, Wan and training run in separate processes. This preset skips
   optional depth/flow losses, RoMa and held-out benchmark evaluation.
   Training logs and optimized poses are under `model/log/` and `model/pose/`.

On failure, fix the reported host, input or model error. If the scene directory
already exists, inspect the partial results and choose a new `--output` to
start over. The environment and model cache are independent of the scene.

## Original benchmark workflow (legacy ViewCrafter data)

The following instructions reproduce the upstream datasets and are **not**
required by `run.py`.

### Environment

This code is built upon [4d-gaussian-splatting](https://github.com/fudan-zvg/4d-gaussian-splatting) and [4DGaussians](https://github.com/hustvl/4DGaussians). To set up the environment, please run:

```shell
conda env create --file environment.yml
conda activate sparse4d
```

### Data preparation

We provide a demo dataset on [HuggingFace](https://huggingface.co/datasets/panwh/SparseCam4D/tree/main).

The expected data layout is:

```
balloon1/
├── depth/
│   ├── cam01/              # per-frame depth maps for training camera cam01 (*.npy)
│   ├── cam06/              # per-frame depth maps for training camera cam06 (*.npy)
│   ├── cam10/              # per-frame depth maps for training camera cam10 (*.npy)
│   ├── cam01.mp4           # depth video visualization
│   ├── cam06.mp4
│   └── cam10.mp4
├── images/                 # all input images, named as <cam>_<time>.png
├── preprocess/
│   ├── time_0000/
│   │   ├── diffusion/      # pseudo-view images generated by ViewCrafter at t=0
│   │   └── sparse/0/       # COLMAP sparse reconstruction at t=0 (cameras.bin, points3D.ply, ...)
│   ├── time_0001/
│   │   └── diffusion/      # pseudo-view images at t=1
│   └── ...                 # time_0002 ~ time_0099, each with diffusion/
├── sfm_transforms_extend.json   # camera intrinsics + extrinsics for all views and timestamps
├── vc_roma_sfm_300.ply          # initial point cloud (SfM + RoMa dense matching)
├── transforms_train.json        # camera poses for training split
└── transforms_test.json         # camera poses for test split
```

**Depth maps** are estimated by [Video Depth Anything](https://github.com/DepthAnything/Video-Depth-Anything) on the training-camera videos.

**Pseudo-view images** under `preprocess/time_*/diffusion/` are synthesized by [ViewCrafter](https://github.com/Drexubery/ViewCrafter) from training cameras to cover additional viewpoints at each timestamp with sparse camera poses estimated by [VGGT](https://github.com/facebookresearch/vggt).

> **Note:** For full data preparation pipeline, please refer to [preprocess](preprocess/README.md).

### Running

**1. Training**

Edit the `source_path` and `model_path` fields in the config file, then run:

```shell
python train.py --config configs/nvidia/balloon1.yaml
```

**2. Pose alignment (before evaluation)**

The SfM camera poses are in a different coordinate system from the original dataset poses. Before evaluating on test cameras, align the poses:

```shell
python scripts/postprocess_pose_sfm2ours.py \
    --model_path $model_path \
    --scene balloon1 \
    --anchor_cam cam01,cam06,cam10
```

This saves `sfm_transforms_to_ours.json` under `$model_path/pose/`.

**3. Rendering and evaluation**

```shell
python render.py --config configs/nvidia/balloon1.yaml --skip_train --iteration 30000
```

## Acknowledgements

This project builds upon the following excellent works:

- [4d-gaussian-splatting](https://github.com/fudan-zvg/4d-gaussian-splatting) — 4D Gaussian Splatting codebase
- [4DGaussians](https://github.com/hustvl/4DGaussians) — HexPlane-based dynamic Gaussian representation
- [FrameCrafter](https://github.com/szqwu/FrameCrafter) — multi-view synthesis for the video workflow in this fork
- [ViewCrafter](https://github.com/Drexubery/ViewCrafter) — video diffusion model for novel-view synthesis used in pseudo-view generation
- [VGGT](https://github.com/facebookresearch/vggt) — feed-forward 3D reconstruction for camera pose estimation
- [Video Depth Anything](https://github.com/DepthAnything/Video-Depth-Anything) — temporally consistent monocular depth estimation

## BibTex

```bibtex
@article{pan2026sparsecam4d,
  title={SparseCam4D: Spatio-Temporally Consistent 4D Reconstruction from Sparse Cameras},
  author={Pan, Weihong and Zhang, Xiaoyu and Zhang, Zhuang and Ye, Zhichao and Wang, Nan and Liu, Haomin and Zhang, Guofeng},
  journal={arXiv preprint arXiv:2603.26481},
  year={2026}
}
```
