# SparseCam4D: Spatio-Temporally Consistent 4D Reconstruction from Sparse Cameras

### [Project page](https://inspatio.github.io/sparse-cam4d/) | [Paper](https://arxiv.org/abs/2603.26481)

> **[SparseCam4D: Spatio-Temporally Consistent 4D Reconstruction from Sparse Cameras](https://arxiv.org/abs/2603.26481v1)**,
> Weihong Pan, Xiaoyu Zhang, Zhuang Zhang, Zhichao Ye, Nan Wang, Haomin Liu, Guofeng Zhang
> **Zhejiang University**, **Inspatio Research**
> **CVPR 2026**

This fork of [SparseCam4D](https://github.com/inspatio/sparse-cam4d) uses
[FrameCrafter](https://github.com/szqwu/FrameCrafter) for novel views from your own videos.
It trains **one native 4D Gaussian scene per recording folder** with SparseCam4D's
distortion fields, not separate splats per frame.

## Train from videos (Ubuntu, one RTX 4090)

**Only the bundled `pp_02_back_to_mat` scene:** from the root of a fresh
clone of this fork, run this one command in Bash on the GPU host:

```bash
bash launch.sh 4DGS/pp_02_back_to_mat
```

This uses the five included videos and writes
`~/4DGS-results/pp_02_back_to_mat/model/chkpnt30000.pth`. No other scene is
trained. Both `launch.sh` and `run.py` default to **turbo**: four denoising
steps with LightX2V **in addition to** FrameCrafter's camera LoRA. This
combination is experimental. It may change view consistency or reconstructed
geometry, and no end-to-end speedup on a 4090 has been established.

**Your own videos:** upload them to `~/4DGS` and run:

```bash
(f=$(mktemp) && trap 'rm -f "$f"' EXIT && curl -fsSL https://raw.githubusercontent.com/jiaweit2/sparse-cam4d/main/launch.sh -o "$f" && bash "$f" ~/4DGS)
```

**Results:** `~/4DGS-results/<scene>/model/chkpnt30000.pth` for each scene.
No manual clone, Conda activation, separate validation command or trial training run is needed.

* **Multiple scenes:** `~/4DGS/take01/01.mp4` through `05.mp4`, then the same
  layout for `take02`, `take03`, etc. Five folders give five independent models,
  not one 25-camera scene. Each immediate non-hidden folder must be a scene.
* **One scene:** put the videos directly in `~/4DGS` (scene name `4DGS`), or
  replace `~/4DGS` in the command with a single scene folder. Don't mix layouts.

Use **3–6 synchronized videos per scene**, one per fixed camera, with substantial
overlap. Number files in physical rig order (lexicographic, so zero-pad numbers).
The launcher checks and extracts **all frames of all scenes** before loading
the models, then calibrates, generates views and trains each scene in folder
name order for **30,000 iterations**. It shares the environment and pretrained
weights, not the trained scenes. It stops on the first error, never edits the
recordings and refuses existing scene outputs, including partial runs. To use
a fresh results parent, append a second path after `~/4DGS` inside the parentheses.

**Host requirements.** Use x86-64 Ubuntu 22.04 or 24.04 with a working
NVIDIA driver for CUDA 12.4 (550.54.15 or newer recommended), Bash, curl and HTTPS access,
a free 24 GB GPU, and enough system RAM for Wan CPU offload (plan for 96 GB or
more). Budget **at least 130 GB free** for the environment, caches and about
89 GB of model files, **plus space for all scenes' images and checkpoints**.

The command runs [launch.sh](launch.sh) only after a successful download.
It uses apt as root or via sudo **only for missing** `git`, `python3`,
`python3-venv`, `build-essential` and `ca-certificates`. It starts with
`/usr/bin/python3` even if Conda is active. It maintains a dedicated clone of
this fork's `main` at `~/.sparsecam4d-launcher` (no spaces in the home path),
only fast-forwards a clean managed clone and leaves other checkouts alone.

No preinstalled CUDA toolkit, Conda, FFmpeg CLI or COLMAP is required. The
launcher does not install or change the driver. First run needs internet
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

### Novel-view sampling

Append **one** option after the input and optional results path, e.g.
`bash launch.sh 4DGS/pp_02_back_to_mat ~/quality-results --preset quality`.
The same options work with `run.py`.

| Option | Steps per target | Adapters |
| --- | ---: | --- |
| `--preset turbo` (default) | 4 | FrameCrafter + LightX2V |
| `--preset balanced` | 10 | FrameCrafter only |
| `--preset quality` (previous default) | 50 | FrameCrafter only |
| `--steps N` | Any positive integer | FrameCrafter only, even for `--steps 4` |

Only turbo downloads the [pinned LightX2V rank-64 adapter](https://huggingface.co/lightx2v/Wan2.1-I2V-14B-480P-StepDistill-CfgDistill-Lightx2v/tree/9bedb7ceaf40d43b47d892382612ff157ca15c52/loras)
(739 MB, SHA-256 checked). It uses the [Wan DMD2 sampler](https://github.com/ModelTC/LightX2V/blob/20701d4ad68fcb884fe42f37deda70b8bdf33215/lightx2v/models/schedulers/wan/step_distill/scheduler.py)
and [four-step settings](https://github.com/ModelTC/LightX2V/blob/20701d4ad68fcb884fe42f37deda70b8bdf33215/configs/distill/wan21/wan_i2v_distill_lora_4step_cfg.json):
`[1000, 750, 500, 250]` before shift 5, guidance 1 (no CFG) and adapter
strength 1. The wrapper merges the deltas on CPU without changing the
cached weights or the 384 camera-ray channels. An incompatible adapter stops
the run rather than switching to unaccelerated inference. Presets affect
only novel views, not calibration or the 30,000 native 4DGS training iterations.

### Optional: use the current clone instead of the launcher's managed clone

From a writable Git clone with the host prerequisites already installed,
`python3 run.py 4DGS/pp_02_back_to_mat` writes to `output/pp_02_back_to_mat`; `--output`
sets the **exact** new scene path. Add `--batch` to accept either layout
and treat `--output` as the **parent** of the scene directories instead.
`--check-input` performs only the CPU decode/timing check, with no model downloads
even in turbo mode. Quote paths with spaces;
the CUDA build requires a checkout path without spaces.

By default the wrapper processes **all frames**, with `--views-per-gap 1`.
FrameCrafter runs once per virtual camera per timestamp: the five cameras
and 114 frames in `pp_02_back_to_mat` require 456 generations. This can be slow
on one card. `--frames` selects an exact prefix, not a sampling interval.
More frames also increase training memory and disk use.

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

On failure, fix the reported host, input or model error. To retry just one
scene, pass its folder and a new results parent to the launcher. The environment
and model cache are independent of the scene.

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
