# SparseCam4D — Preprocessing

**For your own videos, use the [one-command quick start](../README.md#train-from-videos-ubuntu-one-rtx-4090)**
for a single scene or a folder of scenes.
The [matched PP02 recipe](../README.md#train-from-videos-ubuntu-one-rtx-4090)
selects cameras 02–05 explicitly. Four-camera virtual jobs default to eight
interpolations per gap. `SPARSECAM4D_CAMERA_PATH=arc150` requests a calibrated
open arc bounded by 150°. Fresh runs default to
**`SPARSECAM4D_VIRTUAL_SUPERVISION=real`**: initialize from the first VGGT
batch and train on the recordings without virtual views or generation.
`--resume` uses the saved supervision mode.

Virtual modes use per-timestamp VGGT projections in `views.py`.
For `matched-v2`, `calibration.py`
tests a single robust camera fit on disjoint times and background tracks,
and `photometric.py` checks fixed virtual-only color corrections. Both
can decline the fit; inspect `calibration.json` for the reasons and before/after
measurements when available. Raw real RGB still feeds VGGT, initialization
and real training. See the [calibration gates](../README.md#experimental-novel-views).
Static depth spikes lose confidence after scale alignment. Subpixel color footprints
must pass visibility and depth checks. Alpha in `projected/` selects pixels
supported by at least two real cameras. Training pairs each sampled virtual
view with a simultaneous real one and scales sampling by observed area.

Set `SPARSECAM4D_VIRTUAL_SUPERVISION=consensus` for measured projections
only. `direct` uses the same training targets and keeps single-camera hints,
source keys, stationarity and depth in separately hashed `guidance/*.npz`
files. It stops below 20% measured area in any virtual image. After training,
[`direct.py`](direct.py) checks those hints against independent frozen
renders, both temporal neighbors and an adjacent pose. Only verified real
RGB can adjust Gaussian base color. There is no generative model, loss on
unsupported holes or subsequent geometry update. See the
[terminal pass and checkpoint fields](../README.md#experimental-novel-views).

Explicit `wan` uses temporal-only completion with Wan2.2 5B and the four-step
LoRA; `wan-enhanced` adds a spatial sweep and motion verification.
Both Wan modes use the same 17-frame windows
with five frames of overlap, reusing only real projections as context.
`guidance/` contains single-camera RGB hints and sparse source-pixel matches
with stationarity flags. Completed `diffusion/` targets keep the projection mask in alpha.
Enhanced mode preserves `temporal/` results, then sweeps the virtual poses
between real anchors at a fixed timestamp. `spatial/` scores reflect proposal
agreement. Only generated texture passing temporal or motion, source and
cross-pose checks contributes masked RGB and LPIPS gradients to base color.
Enhanced `appearance/` PNGs hold disjoint static and moving confidence channels;
explicit `wan` uses a binary stationary-only mask. All other generated pixels
remain inspection-only. Projection, temporal and spatial stage hashes protect
restart inputs; the prepared digest covers training targets and appearance masks.
Already prepared legacy Wan scenes keep their original training objective;
use a fresh output directory for the [masked workflow](../README.md#experimental-novel-views).
Use `python3 download_models.py --vggt-only` to prefetch just the geometry
model for `real`, `consensus` or `direct`. The launcher installs `video-core.in`
constrained by `video.lock` without the Wan pipeline for these modes. Do not
run the legacy stages below first.

For the [native dual-T4 profile](../README.md#two-t4-gpus-pp02-smoke-and-production),
keep both GPUs visible to `run.py`. FP32 VGGT splits timestamps with one-frame
read-only overlaps and publishes the projection hash only after both shards
finish. Wan uses one noise generator and separate transformer and VAE devices.
Keep `preprocess/wan-progress/` inside the scene for verified in-pass recovery.
`--smoke` requires explicit `wan-enhanced` and a fresh directory; it cannot
resume into training.
For a separate [real-only PP02 reconstruction baseline](../README.md#pp02-real-only-reconstruction-baseline),
`python3 -m scripts.pp02_real` calibrates on early frames only, initializes
and trains from 02/04/05, then scores fixed camera-03 renders after a bounded
400 updates. It neither creates virtual targets nor saves a checkpoint.
The [PP02 camera-03 holdout](../README.md#pp02-camera-03-holdout-no-training)
counts source-only support in `direct` mode, even on rejected views. No
camera-03 action frames are used there. Only the optional `--wan` diagnostic
scores generated detail against unseen action frames; neither trains a scene.

## Legacy benchmark preprocessing (ViewCrafter)

This directory is the `preprocess/` module of the SparseCam4D project. It takes N synchronized fixed-camera videos and produces camera parameters, pseudo views, depth maps, and a time-tagged point cloud for 4DGS training.

## Outputs

| File / Dir | Description |
|---|---|
| `preprocess/time_XXXX/diffusion/` | Pseudo-view images (VGGT + ViewCrafter) |
| `sfm_transforms_extend.json` | All-view all-timestamp camera intrinsics/extrinsics |
| `depth/{cam}/{cam}_{t:04d}_depth.npy` | Per-camera per-frame metric depth maps |
| `vc_roma_sfm_300.ply` | Time-tagged point cloud (SfM + RoMa, optional) |

---

## 1. Clone & Submodule Setup

```bash
git clone <this-repo>
cd preprocess
git submodule update --init --recursive
```

The legacy pipeline uses four submodules under `submodules/`:

- `VGGT` — camera pose estimation and point cloud rendering
- `RoMa` — dense image matching for depth alignment and point cloud merging
- `FlowFormerPlusPlus` — optical flow for motion mask generation
- `VideoDepthAnything` — video depth estimation

`submodules/ViewCrafter/` is a local copy (not a git submodule) — it is already present in the repository.

### 1.1 Model Checkpoints

The pipeline requires the following pretrained checkpoints. Download each to any local path and set the corresponding key in your config file.

| Config key | File | Source |
|---|---|---|
| `vggt_model_path` | `model.pt` | [facebookresearch/vggt](https://github.com/facebookresearch/vggt) |
| `viewcrafter_ckpt_path` | `model_sparse.ckpt` | [ViewCrafter project page](https://github.com/drexubery/ViewCrafter) |
| `roma_indoor_ckpt` | `roma_indoor.pth` | [Parskatt/RoMa releases](https://github.com/Parskatt/RoMa/releases) |
| `dinov2_ckpt` | `dinov2_vitl14_pretrain.pth` | [facebookresearch/dinov2](https://github.com/facebookresearch/dinov2) — or set `HF_HOME` to use a local HuggingFace cache |
| `flowformer_ckpt` | `sintel.pth` | [XiaoyuShi97/FlowFormerPlusPlus](https://github.com/XiaoyuShi97/FlowFormerPlusPlus) |
| `vda_ckpt` | `video_depth_anything_vitl.pth` | [DepthAnything/Video-Depth-Anything](https://github.com/DepthAnything/Video-Depth-Anything) |

---

## 2. Python Environment

```bash
# Other dependencies
pip install -r requirements.txt

# pytorch3d (required for ViewCrafter point cloud rendering)
# Option A — conda (recommended if available for your CUDA version):
conda install pytorch3d -c pytorch3d
# Option B — from source:
pip install "git+https://github.com/facebookresearch/pytorch3d.git@V0.7.8"

# COLMAP (required for SfM stage)
conda install -c conda-forge colmap
```

> `timm==0.6.7` is pinned because FlowFormerPlusPlus uses APIs removed in `timm>=0.9`.

Each submodule may have additional dependencies — refer to the `README` in each submodule directory for details.

---

## 3. Config File

Copy and edit one of the example configs in `configs/`:

```yaml
# Input
cam_root: output/my_scene/images    # directory containing <cam>_<time>.png frames
train_cams: [cam01, cam05, cam10]   # camera names to use (order matters for interpolation)

# Output
output_root: output/my_scene

# Pipeline stages
run_pseudo_views: true
run_sfm: true
run_transforms: true
run_roma_pcd: false    # optional: foreground point cloud merging
run_video_depth: false # optional: metric depth estimation

# Model weights
vggt_model_path: /path/to/vggt/model.pt
viewcrafter_ckpt_path: /path/to/model_sparse.ckpt
roma_indoor_ckpt: /path/to/roma_indoor.pth
dinov2_ckpt: /path/to/dinov2_vitl14_pretrain.pth
flowformer_ckpt: /path/to/sintel.pth

# Runtime
device: cuda
gpu_id: 0
video_length: 25
```

See `configs/balloon1.yaml` for a full example with all options.

---

## 4. Running the Pipeline

```bash
CUDA_VISIBLE_DEVICES=0 python preprocess.py --config configs/balloon1.yaml
```

Or from Python:

```python
from preprocess import preprocess
preprocess("configs/balloon1.yaml")
```

### Pipeline Stages

| Stage | Flag | Description |
|---|---|---|
| 1 | `run_pseudo_views` | VGGT pose estimation → point cloud rendering → ViewCrafter pseudo-view generation |
| 2 | `run_sfm` | COLMAP SfM on time-0 pseudo views |
| 3 | `run_transforms` | Convert SfM poses to JSON; extend to all timestamps |
| 4 | `run_roma_pcd` | RoMa-based foreground/background point cloud merging (optional) |
| 5 | `run_video_depth` | VideoDepthAnything depth estimation + RoMa metric alignment (optional) |

### Input Data Format

Download the following datasets

- [Neural 3D Video Dataset](https://github.com/facebookresearch/Neural_3D_Video)
- [Technicolor](https://github.com/facebookresearch/hyperreel)

Then extract frames from raw videos each scene:

```
DATASET/SCENE/images
├── cam00_0000.png
├── cam00_0001.png
├── ...
├── cam05_0000.png
└── ...
```

Frames are named `{cam}_{time:04d}.png`. The `train_cams` list in the config must match the camera name prefixes and must be ordered consistently (the order determines the interpolation sequence for ViewCrafter). The `cam_root` in the config should refer to `DATASET/SCENE/images`.

---

## 5. Notes

This benchmark path still uses ViewCrafter. It is not a fallback for the
video workflow.
