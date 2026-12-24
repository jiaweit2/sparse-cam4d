# SparseCam4D: Spatio-Temporally Consistent 4D Reconstruction from Sparse Cameras

### [Project page](https://inspatio.github.io/sparse-cam4d/) | [Paper](https://arxiv.org/abs/2603.26481)

> **[SparseCam4D: Spatio-Temporally Consistent 4D Reconstruction from Sparse Cameras](https://arxiv.org/abs/2603.26481v1)**,
> Weihong Pan, Xiaoyu Zhang, Zhuang Zhang, Zhichao Ye, Nan Wang, Haomin Liu, Guofeng Zhang
> **Zhejiang University**, **Inspatio Research**
> **CVPR 2026**

This fork of [SparseCam4D](https://github.com/inspatio/sparse-cam4d) trains
**one native 4D Gaussian scene per folder of synchronized recordings**.
On two T4s the default for a new scene is **real videos → ArtiFixer
(Wan2.1 14B NF4) → one 4DGS fit on real and supported generated views**.
Four cameras give three additional midpoint angles. No trained scene is
needed for generation, and playback does not require diffusion.

Single-GPU runs and the explicit dual-T4 `real` control use only the
recordings. [Post-training feedback](#artifixer-feedback) remains a
separate tool for completed real-only scenes, not a step in the mixed fit.

## Train from videos

Run from the root of a writable checkout containing these changes. The
checked-out launcher uses that revision; do not substitute a launcher from
an older `main`. Review the [project license](LICENSE), [Gaussian Splatting
research license](LICENSE_gaussian_splatting.md), [VGGT terms](https://huggingface.co/facebook/VGGT-1B)
and [third-party notices](preprocess/NOTICE) before use. **Before starting
a mixed run**, review the [ArtiFixer and automatic camera scale terms](#artifixer-feedback).
These models have additional noncommercial restrictions.

**Recordings.** Put 3–6 overlapping fixed-camera videos in one folder.
Zero-pad names in physical rig order; sorting is lexicographic. Use distinct
recordings with the same constant frame rate, start time, frame count,
displayed resolution and square pixels. Use at least two frames and one
video stream per file (MP4, MOV, MKV, AVI, M4V or WebM). Avoid stabilization,
zoom, fisheye distortion and a blurry first frame. The decoder checks
timestamps, not whether the action itself is synchronized.

**Host.** Use x86-64 Ubuntu 22.04 or 24.04, a CUDA 12.4 compatible NVIDIA
driver, Git, Python 3, GCC/G++ 9–13 and a checkout path without spaces. The
single-GPU profile requires a 24 GB BF16-capable GPU. For dual T4, use Python
with pip and exactly two visible Tesla T4s (SM 7.5), **each** with at least
14 GiB total and 13.5 GiB free. VRAM is not pooled.

The first run sets up a private Python 3.11 environment, local CUDA toolkit
and native extensions under `.sparsecam4d/`. No system toolkit, Conda,
COLMAP or FFmpeg CLI is required. Allow internet access for setup and at
least 45 GB free for dependencies, builds and VGGT, **plus** scene data and
checkpoints. A cold mixed run also needs about 90.90 GB for ArtiFixer and
1.335 GB for automatic scale. [Private NF4 and prompt caches](#reuse-wan-across-clips-and-sessions)
can reduce these downloads. Use persistent disk, not a RAM filesystem.

### Single scene on two T4s

For example, use the four consecutive PP02 recordings 02–05. These commands
create a new input folder of links, not copies. Keep it for resume. Substitute
your own camera folder and omit `arc150` for a general rig.

```bash
mkdir "$HOME/pp02-02-05" &&
  ln -s "$PWD"/4DGS/pp_02_back_to_mat/pp_02_back_to_mat_0[2-5]_*.mp4 "$HOME/pp02-02-05/"
export SPARSECAM4D_GPU_PROFILE=dual-t4
unset SPARSECAM4D_VIRTUAL_SUPERVISION
python3 run.py ~/pp02-02-05 --check-input
SPARSECAM4D_CAMERA_PATH=arc150 python3 run.py ~/pp02-02-05 --output ~/pp02-t4 \
  --caption "A dog near a mat."
```

`--check-input` is a CPU decode/timing check with no model downloads.
The last command is **full training**, not a smoke test. It writes
`~/pp02-t4/model/chkpnt30000.pth`. `--output` is the exact scene directory
unless `--batch` is used. Omit it for `output/<input-folder-name>`.
Use a new location outside the recordings, runtime and model cache.
`--frames N` uses the first N frames of every camera, **not fewer optimizer
iterations**. For a short reconstruction check use the [PP02 real-only
baseline](#pp02-real-only-reconstruction-baseline).

`--caption` is optional. Keep it factual; the default is “The same subjects
and surroundings as in the reference photographs, seen from another camera.”
If known, supply `--baseline-m METERS` for the **measured distance between
the first two optical centers in filename order** (02 and 03 here). This
sets the scale for all gaps and bypasses MoGe. Otherwise the launcher
estimates scale before generation. An unreliable estimate stops the run;
use a measured baseline in a fresh output rather than guessing.

For a **real-only control** on the same two T4s, use a separate output:

```bash
SPARSECAM4D_GPU_PROFILE=dual-t4 SPARSECAM4D_VIRTUAL_SUPERVISION=real \
SPARSECAM4D_CAMERA_PATH=arc150 python3 run.py ~/pp02-02-05 --output ~/pp02-real-t4
```

### Single GPU or multiple scenes

On a supported single GPU leave `SPARSECAM4D_GPU_PROFILE` unset. With
`dual-t4` exported, the same batch interface uses the pair for each scene.

```bash
bash launch.sh 4DGS/pp_02_back_to_mat
bash launch.sh ~/recordings ~/results
```

The first example uses all five bundled recordings and writes
`~/4DGS-results/pp_02_back_to_mat/model/chkpnt30000.pth`. The second
accepts either a single camera folder or a parent with one folder per scene.
Do not mix layouts. It is equivalent to `python3 run.py ~/recordings --batch
--output ~/results` after host setup. The shell wrapper can use apt with
root or sudo for missing Ubuntu prerequisites. It never changes the driver.
All inputs are checked and extracted before model setup. For mixed batches,
the launcher shares one pair of VGGT models, then one pair of ArtiFixer
replicas and the prepared prompts across all pending scenes. `--caption`
and `--baseline-m` apply to the whole batch; use separate commands if they
differ by scene. Scenes train in name order, each with its own optimizer.
The launcher stops on the first error.

### Preparation and training

Real frames fit inside 1280×720 without cropping or stretching. Only the
ArtiFixer inputs and generated targets use a separate 512×288 center crop,
with matching intrinsics, depth and masks.

1. One joint VGGT-1B prediction on the first synchronized frames establishes
   a common scale, camera poses, intrinsics and depth. It runs in FP32 on T4.
2. The rig check uses static tracks at 15–20 sampled times with separate
   validation frames and locations. Each adjacent pair needs at least 24
   distributed fitting tracks and 10 validation tracks. The median error must
   fall by at least 0.25 pixel and 10%, without a median or p90 regression
   above 0.1 pixel overall, per camera or per pair. Short clips and weak fits
   keep the VGGT rig. Inspect `calibration.json` for the decision. Training
   photos are not photometrically corrected.
3. Up to 120,000 real-derived points initialize the scene. Mixed runs also
   align VGGT depth at each instant to the fixed rig. After releasing VGGT,
   the launcher estimates scale by comparing VGGT and MoGe-2 depth at the
   middle instant. Only the ArtiFixer camera controls use metric units.
4. **Mixed only:** at each instant and adjacent pair, real depth and RGB
   supply a 25-pose projected RGB/opacity sweep. ArtiFixer sees the full
   sweep, calibrated rays and both real photos from that instant. Only the
   midpoint is a training candidate. `generated/support.json` counts pixels
   that agree with both real views. Empty targets are skipped; a gap with
   no usable targets stops the run. This limits hallucinations but cannot
   guarantee subject identity or correct motion.
5. After generation exits, the native trainer runs **once** for 30,000
   iterations with a 600,000-point budget. In mixed training GPU 0 takes a
   real photo and GPU 1 a same-time midpoint or another real photo. Each
   epoch uses every real photo and every supported midpoint. Only real
   views drive densification; the weaker masked RGB and projected-depth
   losses update base color and position, not camera poses. The rig stays
   fixed. The real-only control keeps two real views and pose optimization.
   Both dual-T4 paths use **one Adam optimizer on GPU 0**.

See [preprocessing](preprocess/README.md) for target files, masks and
gradient counts. Training saves checkpoints, not encoded videos.

| Environment variable | Default | Purpose |
|---|---|---|
| `SPARSECAM4D_GPU_PROFILE` | `single` | `dual-t4` enables the paired profile. Keep it on resume. |
| `SPARSECAM4D_VIRTUAL_SUPERVISION` | `artifixer` on dual T4, `real` on single | `real` disables generation. `artifixer` requires two T4s. Unset to resume the saved mode. |
| `SPARSECAM4D_CAMERA_PATH` | `linear` | Interpolate camera centers and rotations between adjacent cameras. `arc150` checks a subject-centered open arc for exactly four ordered inputs, up to 150°. |
| `SPARSECAM4D_VGGT_EDGE` | `518` | `672` uses more memory for a denser initialization grid; training size is unchanged. |
| `SPARSECAM4D_PROJECTION` | `auto` | Use CUDA for unprojection with at least 1 GiB free, otherwise CPU. `cpu` and `cuda` force a path; VGGT still needs CUDA. |
| `SPARSECAM4D_PREFETCH` | `1` | Stage the next training batch when memory permits. `0` loads on demand. |
| `SPARSECAM4D_CONCURRENT_VIEWS` | `0` | On one GPU, `1` can overlap frozen SSIM target computation. Two T4s already render concurrently. |

### Checkpoints and resume

Repeat the original command with `--resume`, keeping the paths, recordings,
GPU profile, `--frames` limit and scene files. Omit the caption, baseline and
geometry overrides to reuse their recorded values. Examples:

```bash
SPARSECAM4D_GPU_PROFILE=dual-t4 python3 run.py ~/pp02-02-05 --output ~/pp02-t4 --resume
bash launch.sh ~/recordings ~/results --resume
```

`capture.json` binds the inputs, configuration and, for mixed scenes, model
pins, caption and scale request. The launcher verifies the latest completed
stage: `extracted.sha256`, `projected.sha256`, `generated.sha256` (mixed
only) or `prepared.sha256`. Projection includes the fixed rig and, for mixed
runs, depth and camera controls. Interrupted generation reuses each verified
midpoint and computes only missing ones. After generation, finishing the
configuration or resuming training needs no model inference. Completed
scenes are skipped. A changed target or mismatched receipt is an error.

Keep `model/chkpnt7000.pth`, `chkpnt15000.pth`, `chkpnt30000.pth` and their
`.sha256` receipts. The newest valid save restores poses, optimizer, sampler
and random states. Matching older rolling saves are still recognized. With
no save, training restarts at step one; if saves exist but none validate,
the launcher stops. No saves are pruned. GPU results need not be bit-identical.

**Compatibility.** Existing matching real captures stay real on resume and
keep their hashes, including older manifests with unused model pins. Use
a fresh output for a mixed fit. `consensus`, `direct`, Wan2.2 5B
and its LoRA, `wan-enhanced`, `--views-per-gap` and the virtual `--smoke`
pipeline are retired from the launcher. Legacy virtual, unmarked, lower-resolution,
smoke and evaluation captures are not converted. Keep the original checkout
for those runs or start a fresh scene. Never edit a saved manifest to change
its mode.

### Model downloads

The launcher fetches [VGGT-1B](https://huggingface.co/facebook/VGGT-1B)
(5.03 GB). Mixed runs also fetch ArtiFixer 14B, plus MoGe-2 when no
baseline was supplied. The standalone downloader defaults to VGGT.
To inspect the lists or prefetch without training:

```bash
python3 download_models.py --list
python3 download_models.py
python3 download_models.py --artifixer --list
python3 download_models.py --moge --list
```

`--vggt-only` is an alias for the default. `--alexnet` is a separate preset
for optional benchmark perceptual loss. The downloader uses HTTPS, resumes
partial files where supported and checks sizes and SHA-256 before reuse.
Use the same `~/.cache/sparsecam4d/models` or set `SPARSECAM4D_MODEL_DIR`
to the same absolute persistent directory for all commands. Move a reported
corrupt file aside before retrying.

## ArtiFixer feedback

The following model terms and cache options apply to both pre-training
generation and optional post-training feedback.

**Noncommercial research and development only.** Review
[NVIDIA's model terms](https://huggingface.co/nvidia/ArtiFixer#licenseterms-of-use)
before downloading. The separate **90.90 GB** preset verifies the
[pinned source](https://github.com/nv-tlabs/ArtiFixer/tree/753543c2b39090c54517b8ed59f7f7c72fffbd6d),
[distilled `artifixer-14b.pt`](https://huggingface.co/nvidia/ArtiFixer/tree/4d82a1472e8cae0e7b40a96c7fdda6c35cc2f5fc)
(67.64 GB) and [Wan2.1 14B](https://huggingface.co/Wan-AI/Wan2.1-T2V-14B-Diffusers)
configuration, tokenizer, UMT5 and VAE. This is the camera-conditioned
ArtiFixer checkpoint, not plain Wan. No separate reconstruction or captioning
model is used.

**Automatic camera scale** also uses [Microsoft MoGe-2 ViT-L Normal](https://huggingface.co/microsoft/moge-2-vitl-normal/tree/645fabb53d03bef4aba84af20855c47b5dc0fe50).
Review its [CC BY-NC-SA 4.0 weights and upstream dataset terms](https://huggingface.co/microsoft/moge-2-vitl-normal#license-and-usage)
before use. The first estimate fetches **1.335 GB** including the 1.324 GB
checkpoint, [MoGe code](https://github.com/microsoft/MoGe/tree/07444410f1e33f402353b99d6ccd26bd31e469e8)
(MIT, DINOv2 Apache 2.0) and [utils3d](https://github.com/EasternJournalist/utils3d/tree/3fab839f0be9931dac7c8488eb0e1600c236e183)
(MIT). To prefetch just these verified files, use `python3 download_models.py --moge`.

### Optional repair of a real-only fit

Start from a **completed dual-T4 real scene** with the prepared data, fitted
poses and verified final checkpoint. `--left` is the zero-based index of the
first of two adjacent cameras in sorted filename order. For the four-input
example above, `--left 0` selects recordings 02 and 03. Provide a short,
factual caption. Omit `--baseline-m` for automatic scale:

```bash
export SPARSECAM4D_GPU_PROFILE=dual-t4
unset SPARSECAM4D_VIRTUAL_SUPERVISION SPARSECAM4D_CAMERA_PATH
python3 download_models.py --artifixer 14b
python3 -m scripts.artifixer ~/pp02-real-t4 --frame 49 --count 1 \
  --left 0 --caption "A dog near a mat."
```

VGGT coordinates have no guaranteed physical unit. Once per scene, MoGe
estimates metric depth for **one synchronized middle frame per real camera**.
The workflow compares it with trustworthy camera-space depth from the
original 4DGS, then converts the selected fitted camera-center distance
to meters **only for ArtiFixer**. It never rescales the scene or uses MoGe
depth for training, verification or surface additions. Consistent monocular
predictions can still share a scale bias; this is not a physical measurement.

If you know the separation, add `--baseline-m METERS` with the **measured
distance between the selected optical centers** (finite and positive).
This bypasses MoGe entirely. If coverage is insufficient or cameras
disagree, automatic calibration stops before creating a round; retry with
the measurement rather than guessing. Renderer, model and checkpoint errors
are reported separately; a baseline is not a fix for those errors. All
repair checks still apply.

Wan2.1 14B with NF4 is the only supported ArtiFixer model. The download
commands `--artifixer` and `--artifixer 14b` select the same assets.
For feedback, `--model 14b` is optional. `--frame` is zero-based;
`--count` can span any consecutive interior range with a real frame on
**each** side. For example, `--frame 45 --count 9` evaluates 45–53 using
44–54 for context. Use a new round or an unused output scene for a different
request. For **surface repair instead of color**, add `--repair-surfaces`
to the chosen feedback command before starting it.

### Reuse Wan across clips and sessions

Mixed runs automatically load the selected weights once for all pending
gaps and scenes. They do not need `--prefetch-artifixer` or a separate
feedback command. **For a real-only batch** intended for later feedback,
optionally add `--prefetch-artifixer`:

```bash
export SPARSECAM4D_GPU_PROFILE=dual-t4
SPARSECAM4D_VIRTUAL_SUPERVISION=real python3 run.py ~/recordings --batch --output ~/results --prefetch-artifixer
```

After the first scene's preparation, one CPU-only downloader starts alongside
`train.py`. It fetches and checks the `--artifixer 14b` preset, not MoGe. It
does **not** load Wan, reserve VRAM or start repair. The launcher waits for
the downloader after training. A failed download reports an error without
invalidating completed scenes; retry `python3 download_models.py --artifixer`.
An already finished `--resume` does not start a download.

**For post-training feedback**, use `--next` for each additional, distinct trained
scene. Repeat the options, including `--resume` where needed, for each scene:

```bash
python3 -m scripts.artifixer ~/results/take-a --frame 45 --count 9 \
  --left 0 --caption "A dog near a mat." \
  --next ~/results/take-b --frame 20 --count 5 \
  --left 1 --caption "A dog picking up a ball."
```

The launcher stages supported windows for all scenes on disk before loading
**one pair** of 14B replicas. Each scene keeps its own cameras, scale, photos,
caption, seeds and receipts. Wan is released before native verification and
fitting. Budget temporary space for all staged scenes together. A round with
no verified support still reports failure but does not discard another
scene's results. Use `--render-to` separately.

**Across fresh sessions**, optionally export a private NF4 cache on the first
generation or eligible repair. Before download and model setup, set:

```bash
export SPARSECAM4D_NF4_CACHE="$HOME/private/wan14b-nf4"
unset SPARSECAM4D_NF4_SHA256 SPARSECAM4D_PROMPT_CACHE
```

Use a **new** directory outside the scene and allow space for both the dense
weights and the packed copy. The first actual Wan load writes `manifest.json`
and 41 safetensors shards. Save the printed `SPARSECAM4D_NF4_SHA256` separately
from those files. Keep the weights and derived caches private and follow
the model terms above. Nothing is uploaded automatically.

In a later session, mount the complete directory read-only and set these
variables **before** downloading, generating or running repair:

```bash
export SPARSECAM4D_NF4_CACHE=/kaggle/input/my-private-cache/wan14b-nf4
export SPARSECAM4D_NF4_SHA256='<trusted digest printed at export>'
# Optional: only when this directory contains every requested prompt.
export SPARSECAM4D_PROMPT_CACHE=/kaggle/input/my-private-cache/prompts
python3 download_models.py --artifixer --list
python3 download_models.py --artifixer
```

The packed path skips the 67.64 GB checkpoint and re-quantization. The
remaining preset is 23.25 GB, or **509 MB** with a matching prompt cache
(excluding the private files and optional MoGe). The prompt directory is
`Wan-AI/Wan2.1-T2V-14B-Diffusers/<revision>/prompts` under the original
model cache. For a new caption, unset `SPARSECAM4D_PROMPT_CACHE` and fetch
the text assets again. Never take a replacement digest from an untrusted
mount. Wrong pins, partial files, changed shards or incompatible runtime
versions stop inference rather than silently switching models.

### What post-training feedback can change

- The fitted scene renders a 25-pose sweep between the real cameras at each
  instant. Native rendering and visibility checks distribute independent
  cameras across the cards. A sliding three-instant check looks for geometric
  support and a possible improvement **before loading the generator**. A
  skipped center can still supply context for a neighbor. If no window
  qualifies the command stops without generator inference or a new checkpoint.
- Each model input contains all 25 native RGB/opacity views, calibrated rays
  and both real photos from that same instant, center-cropped to 512×288.
  The model never sees motion as camera travel. The launcher stages UMT5
  layer by layer and reuses verified prompt embeddings for identical captions,
  assets and runtime versions. On a cold load it memory-maps the checkpoint, packs each
  block projection once with `bitsandbytes==0.47.0` (NF4, 64 weights per scale)
  and copies packed data with independent quantization state to each T4.
- The replicas process different instants concurrently. Each keeps its
  seven-latent sequence intact, with FP32 VAE and four steps of FP16
  memory-efficient attention. An odd last instant runs once. Models are
  reused across batches. Native scenes and diffusion replicas are released
  between phases; real-camera training never competes with inference for VRAM.
- Seven interior probes are checked against real projections, adjacent
  tested angles and both neighboring instants. Static points require stable
  visibility and correspondence. Moving color candidates require matching
  real and generated motion tracks and receive lower weight. Conflicts veto
  admission. All real cameras in the window participate in the final checks,
  not just the two model references.

**Color (default):** four bounded updates affect only base color (DC), by
at most four RGB levels per round. Real and masked repair derivatives run on
separate cards; one update rejects opposing gradients. Empty rays cannot
gain coverage in this mode. A nonzero generated contribution, better repair
RGB error and no increase in aggregate real RGB error are required.

**Surfaces (`--repair-surfaces`):** add at most 32 time-local Gaussians per
requested instant for small gaps with opacity below 0.75, including zero.
The original real scene must supply stable depth, both real projections must
agree and no visible photograph may contradict the result. Positions come
from that geometry, never from generated RGB or previous additions. Color
weights real observations 3:1 over the generator. Peak opacity is at most
0.5. Zero velocity and a quarter-frame temporal scale keep additions out
of adjacent recorded frames. Existing splats and poses stay fixed.

The parent and reloaded surface candidate render concurrently. Every selected
ray must gain coverage and improve RGB agreement. No real frame may have a
higher RGB RMSE, and no real pixel's error may increase by more than two
levels. These are fitting checks, **not held-out quality measurements**.
Neither mode guarantees better detail, recovers unseen backsides or corrects
arbitrary moving shapes. Missing assets, invalid hardware or a failed check
stop the round rather than substituting a model or publishing a false success.

### Repair outputs, storage and resume

For automatic runs, keep `~/pp02-real-t4/artifixer/camera-scale.json`. It records
the estimator, source versions, original scene and checkpoint hashes,
sampled frame, per-camera support and fitted meters per scene unit. Later
rounds can reuse it even for a different pair. A changed or mismatched
receipt is rejected, not silently recalibrated. Restore the matching receipt
for resume; move a stale one aside only to start a fresh calibration.

Results go to `~/pp02-real-t4/artifixer/round-0001/`. Keep the following files:

- `request.json` binds the base and parent checkpoints, cameras, times, model,
  revision, quantization, seed and options. `sweep-*.npz` and `.sha256`
  receipts keep native RGB/opacity/depth for the two endpoints and seven
  probes, the seven predictions and both photos. This is **18,579,456 raw
  bytes per generated instant**, including context instants, instead of
  52,494,336 for a full sweep cache. Existing verified full sweeps are readable.
- `support.json` and `confidence.npz` record skipped windows, accepted and
  rejected pixels, confidence and, for surface repair, selected additions.
  Allow another 4.13 MB per requested instant for confidence. RAM use is
  bounded by sliding windows and inference pairs; temporary full model inputs
  on disk can reach about 32 MB per needed instant before inference.
- Successful rounds add `scene.pth` and `result.json` with hashes, fitting
  errors and changed DC entries or added splats and opacity. These two files
  can render without the generator or its weights. This is **not** an Adam
  recovery checkpoint.

Repeat the **identical** feedback command with `--resume` to reuse verified
sweeps. Keep `--baseline-m` omitted for automatic runs, or repeat the original
measurement for manual runs. Rounds with a missing or different model
cannot be resumed or extended. You can still render an accepted native
checkpoint without loading ArtiFixer. To retry rejected work with new
options, move the failed round aside first; do not change its manifest.

```bash
SPARSECAM4D_GPU_PROFILE=dual-t4 python3 -m scripts.artifixer \
  ~/pp02-real-t4/artifixer/round-0001/scene.pth --frame 49 --render-to ~/pp02-frame49-round1
```

This renders RGB only, writing `00.png` through `24.png` in pose order to a
new directory. To refine the updated scene, run feedback against `~/pp02-real-t4`
with `--round 2` instead of `--resume`. Each round requires the previous
accepted checkpoint and writes a new directory. The original `model/` and
production recovery state remain unchanged.

## PP02 controls

### PP02 real-only reconstruction baseline

Run [the bounded evaluator](scripts/pp02_real.py) from the checkout on two
T4s. It reads the bundled videos directly. Use a **new** output directory:

```bash
SPARSECAM4D_GPU_PROFILE=dual-t4 SPARSECAM4D_VIRTUAL_SUPERVISION=real \
SPARSECAM4D_CAMERA_PATH=linear SPARSECAM4D_VGGT_EDGE=518 SPARSECAM4D_PROJECTION=auto \
python3 -m scripts.pp02_real ~/pp02-real-eval
```

This installs the native core runtime and fetches only VGGT. The four-camera
rig uses frames **0–43** for calibration. If the fit is rejected, the original
VGGT poses remain in use; inspect `calibration.accepted`, `reason` and
`pair_counts` in `control.json`. Camera 03 is absent from the frame-45
initialization cloud and all 27 training images (02, 04 and 05 at **45–53**).
There is no virtual trajectory, generation, repair or coverage requirement.

The native trainer runs **401 real pairs, 400 Adam updates** before any
densification or pose optimization. It renders the fixed camera-03 pose at
all nine matching times before and after fitting. This is a short baseline,
not convergence or a resumable checkpoint.

- `control.json` records the initial point cloud hash, real/virtual view
  counts, nonzero finite DC gradients before reduction and peak memory per
  GPU, Adam updates, changed base colors and per-frame opaque pixel counts
  (alpha at least 0.95, **not** corroboration).
- `predictions.npz` contains both RGB clips. Only after they are saved does
  the scorer decode the withheld action. `report.json` compares `initial` and
  `trained` against uncorrected camera-03 RGB over **all pixels**, moving
  subject and quiet background, including edge, drift and timing controls.
  Errors are in RGB byte units, lower is better. `subject.png` shows every
  action frame. Pose or exposure errors also affect these scores.

To score separately on CPU, copy only `control.json` and `predictions.npz`
to a fresh directory. From a checkout with the same recordings and core
dependencies installed, run `python -m scripts.pp02_real --score-only DIRECTORY`.
This checks the paired fit, frame split, source and prediction hashes before
reading the withheld frames. It never starts GPU setup or training.

**Measured control (published parent `177da46`, not a GPU run of this
evaluator):** a standalone run used that revision's native real-only path
and the split above. Each Tesla T4 contributed a finite, nonzero base-color
gradient on 401/401 real views, with zero virtual views. Peak PyTorch
allocations during the short fit were 1.10 and 0.95 GiB, excluding VGGT
setup. The fit updated 120,000 Gaussians without densification. These are
not memory estimates for a full training run.

Camera-03 errors over frames 45–53, **initial render → after 400 updates**:

| Region | Pixels | RGB MAE | Edge error | Temporal drift |
|---|---:|---:|---:|---:|
| All | 8,294,400 | 138.74 → 35.88 | 4.20 → 4.17 | 8.18 → 17.74 |
| Moving subject | 306,825 | 91.64 → 35.61 | 8.77 → 8.60 | 36.57 → 38.71 |
| Quiet background | 6,328,430 | 145.48 → 37.05 | 3.18 → 3.15 | 6.85 → 16.75 |

The dark initialization got brighter, but the dog and mat remained blurred
and temporal drift **increased**. On the seven interior frames the moving
subject matched the next truth frame slightly better than the correct one
(34.40 vs. 34.92 MAE). This does not establish a timing offset. Calibration
retained the original VGGT poses: cameras 02–03 had only 7 fitting and
2 validation tracks, below the respective minimums of 24 and 10. This is
a short reconstruction baseline, not evidence for or against ArtiFixer.

### PP02 camera-03 holdout (no training)

Use [the standalone diagnostic](scripts/pp02_holdout.py) to count projection
support on two T4s without the training extensions. `direct` below applies
**only to this diagnostic**, not to `run.py`.

```bash
git submodule update --init --checkout -- preprocess/submodules/VGGT
uv venv --python 3.11.13 .sparsecam4d/holdout
uv pip install --python .sparsecam4d/holdout/bin/python -r preprocess/video-core.in -c preprocess/video.lock
PYTHONPATH="$PWD/preprocess/submodules/VGGT" \
SPARSECAM4D_GPU_PROFILE=dual-t4 SPARSECAM4D_CAMERA_PATH=arc150 \
SPARSECAM4D_VGGT_EDGE=518 SPARSECAM4D_PROJECTION=auto \
SPARSECAM4D_VIRTUAL_SUPERVISION=direct \
.sparsecam4d/holdout/bin/python -m scripts.pp02_holdout \
  ~/pp02-holdout-work ~/pp02-holdout-report --download
```

Use two new, separate directories on each invocation. Omit `--download` to
require cached weights. Four-camera calibration uses only frames 0–43.
The diagnostic checks all 24 virtual poses at frames 0, 21 and 42. At
frames **45–53**, only 02, 04 and 05 supply evidence for the actual camera-03
pose and two neighboring poses. Every checked pose/time needs 20%
corroborated coverage. `direct` continues **counting** even after a coverage
failure, not training or admitting texture. `report.json` separates measured
pixels, single-source hints and unsupported holes. It never uses camera-03
action RGB or treats a second projection of the same hint as a frozen render.

**PP02 result (CPU replay of cached VGGT predictions, 518×294 grid):**
46/72 four-camera checks failed, including all 24 in the 04–05 gap. All
27 three-source checks failed. At the camera-03 pose, 150,335 of 8,294,400
pixels were measured (1.81%), 3,108,897 were hints (all blocked by coverage)
and 5,035,168 were unsupported. Even the subject support upper bound allowed
only 90 consecutive-frame pairs, below 512. This is a **projection diagnostic**,
not a held-out render or evidence of a quality gain.

## Original benchmark workflow

These upstream instructions use **already prepared benchmark data** and a
separate environment. They are not required by `run.py`. This checkout no
longer includes the ViewCrafter/RoMa/FlowFormer++/Video Depth Anything
preparation stack. Existing benchmark data and metric paths remain usable.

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
- [NVIDIA ArtiFixer](https://github.com/nv-tlabs/ArtiFixer), [Wan2.1](https://github.com/Wan-Video/Wan2.1) and [Diffusers](https://github.com/huggingface/diffusers) — dual-T4 training views and optional post-training repair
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
