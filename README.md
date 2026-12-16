# SparseCam4D: Dual T4

### [Project page](https://inspatio.github.io/sparse-cam4d/) | [Paper](https://arxiv.org/abs/2603.26481)

> **[SparseCam4D: Spatio-Temporally Consistent 4D Reconstruction from Sparse Cameras](https://arxiv.org/abs/2603.26481v1)**,
> Weihong Pan, Xiaoyu Zhang, Zhuang Zhang, Zhichao Ye, Nan Wang, Haomin Liu, Guofeng Zhang
> **Zhejiang University**, **Inspatio Research**
> **CVPR 2026**

This fork of [SparseCam4D](https://github.com/inspatio/sparse-cam4d) projects
synchronized footage into virtual cameras and uses
[Wan2.2 TI2V-5B](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B-Diffusers)
with the [Perflow-Shuai NonAR DMD four-step LoRA](https://huggingface.co/Perflow-Shuai/Wan2.2-5B-NonAR-DMD-4Step-LoRA-r64-iter1600/tree/3e23ff0e949cec32c3dce7213fc55e182c9f142c)
to complete missing regions. The adapter is required, not an optional preset.
It trains **one native 4D Gaussian scene per recording folder** with SparseCam4D's
distortion fields, not separate splats per frame.

## Kaggle Notebooks: Cookie Toy on one or two T4s

In a new Kaggle Notebook, enable **Internet** and select **GPU T4 x2** if
offered. One visible T4 also works as a target. Start with idle GPUs and
paste this **single cell**. It runs only `4DGS/cookie_03_toy`: all **five
real cameras, 204 frames each**, four virtual cameras, one **1280×720,
30,000-step** scene. Wan fills missing regions at the new resolution before
training; it does not enlarge previously generated 480p views.

```bash
%%bash
set -euo pipefail
mkdir -p /kaggle/temp
curl -fsSL https://raw.githubusercontent.com/jiaweit2/sparse-cam4d/dual-t4/launch.sh -o /kaggle/temp/launch-t4.sh
bash /kaggle/temp/launch-t4.sh --kaggle
```

**Rerun the same cell** to resume a matching 720p scene in place. An older
480p scene cannot continue at 720p. If you have an old run, **let it finish
and save its output separately**. Use the cell above in a fresh Kaggle
session without `--restore` for 720p. The launcher rejects missing or
different capture profiles without overwriting the old data.
See [performance controls](#dual-t4-performance-controls) before changing
geometry or Wan settings on a new run.

The [launcher](launch.sh)
uses `dual-t4` in `/kaggle/temp/sparsecam4d-t4`. It can migrate its own clean,
unlocked checkout from the previous T4 branch in place, preserving paths,
caches and outputs. Only fast-forward updates are allowed.
The [Kaggle entry point](kaggle_t4.py) keeps the Python 3.11 environment,
CUDA 12.4 toolkit, builds and shared `sparsecam4d-models` cache under
`/kaggle/temp`. It doesn't install system packages or change the driver.
The scene stays **outside** the checkout at `/kaggle/working/cookie_03_toy/`:

* Training writes only `model/chkpnt7000.pth`, `model/chkpnt15000.pth` and
  `model/chkpnt30000.pth`, each with a matching `.sha256` receipt.
* Training never exports a video at a checkpoint, on resume or at completion.
  An MP4 from an earlier run is neither required nor replaced.

**Across sessions:** before the VM expires, save/export the **entire**
720p `cookie_03_toy` directory, including `capture.json`, images, projections,
stage hashes, config, model files and receipts. Verify the saved output is
complete; a checkpoint alone is not enough. A fresh **Save & Run All** is
a new run, not a snapshot of an interactive session. Attach the prior
notebook output as an input in the new session. For the first run only,
replace the last line of the cell with this, using the actual input path:

```bash
bash /kaggle/temp/launch-t4.sh --kaggle --restore /kaggle/input/YOUR-OUTPUT/cookie_03_toy
```

This copies the read-only scene back to the same writable path and refuses
to replace an existing scene. Subsequent runs omit `--restore`. Finished
stages are verified and skipped; an interrupted Wan stage replays from
the projections. A training-only resume doesn't fetch Wan or VGGT again.
See [recovery details](#checkpoints-and-resume-after-an-interruption).

**Resources:** check your account's accelerator availability, quota, session
time and output limits. The launcher checks for 12 GiB host memory and, on
a cold start after cloning, budgets about **56.2 GB** of scratch (including
40.12 GB of weights) and **15.1 GB** for a new scene. It counts both if the
volumes are shared and caps its saved-output budget at **20 GB** even if
`df` shows more. Start with `/kaggle/working` nearly empty. The estimate
allows 8.1 GB for uncompressed real RGB, projected RGBA and refined RGB,
three 2 GB checkpoint slots including an in-progress save, and 1 GB for
overhead. Existing rolling saves count as extra space on resume or restore.
Training reads real PNGs from `images/`; only the timestamp-zero
calibration keeps a second copy of its real views in `diffusion/`.
Actual PNG compression and checkpoint sizes vary; check space before
saving a version. These estimates do not guarantee a fit or that 720p
will finish in one session. The scratch cache is disposable and may need
downloading again on a new VM.

**VGGT projection** uses both visible T4s. `cuda:0` first uses all five
views at timestamp 0 to estimate the fixed camera rig and build `vggt.ply`.
The second worker waits for that calibration before loading its own VGGT
copy from the shared cache. Each worker then estimates fresh depth and
confidence for its timestamps, keeping all five views together. Both align
depth to the same rig and write separate projection images and masks.

For Cookie Toy, look for these assignments and a `VGGT cuda:0: fixed rig
and vggt.ply ready from timestamp 0` message. Each GPU has its own progress
counter. Timestamp 0 is included in the first worker's count, not repeated.

```text
VGGT cuda:0: timestamps 0..202 stride 2 (102 groups, 5 cameras each)
VGGT cuda:1: timestamps 1..203 stride 2 (102 groups, 5 cameras each)
```

Only after both workers succeed does the launcher write `projected.sha256`
and advance to Wan. A failed projection restarts from timestamp 0 on resume.
Already verified projections are reused, including those made on one GPU.

**Wan refinement** starts after VGGT exits. The first two visible T4s each
load a resident Wan model from the same cache, one at a time to limit host RAM spikes.
They then refine independent virtual cameras in parallel (IDs 1 and 5 on
`cuda:0`, 3 and 7 on `cuda:1`). Each view has its own random seed and
ordered overlapping windows. A worker failure stops the stage. Only after
both finish does the launcher finalize one scene.

**4DGS training** on Kaggle also uses both visible T4s by default. One
sampler supplies the same two views per step, in order, including pairs of
two real or two generated views. Each T4 renders and backpropagates one
half-weighted loss concurrently. The primary combines gradients, uses only
real views for densification, and owns the scene, poses, pruning and
checkpoints. The second T4 retains a render copy. Each GPU renders directly
from one packed spherical harmonic (SH) buffer, rebuilt only when loading
or replacing the cloud. DC and higher bands still have separate gradients,
Adam moments and learning rates. The devices exchange only visible, active-band
gradients for the large higher-band group and mirror its Adam updates. The
trainer checks coefficients and mirrored moments in bounded chunks before
publishing each save. A worker error or mismatch stops training; rerun from
the last verified save.

For generated views the primary evaluates the scene-wide HexPlane
regularizer once per batch, weighted by the number of generated samples.
After the fields freeze it reuses the constant penalty.
Each view still has its own distortion and image losses. The second GPU
refreshes changed distortion parameters just before using that time range,
rather than copying all five fields after every update.

**Single-T4 fallback:** use the same cell with this last line to keep parallel
VGGT and Wan preprocessing but train on one GPU. The checkpoint format is unchanged;
you can switch either way on resume.

```bash
SPARSECAM4D_TRAIN_GPUS=1 bash /kaggle/temp/launch-t4.sh --kaggle
```

With only one visible T4 the default cell already uses it. To restrict
**all** stages to one GPU, set `CUDA_VISIBLE_DEVICES` to its ID or UUID
before launching. If a selected GPU fails preflight, the launcher stops
rather than silently switching. Outside Kaggle, training defaults to one
T4; set `SPARSECAM4D_TRAIN_GPUS=auto` to opt in to two.

**Training memory:** the default `SPARSECAM4D_TRAIN_MEMORY=auto` budgets
each T4 separately. Look for `Gaussian memory cuda:0` and `cuda:1`.
The trainer checks free VRAM, reusable allocator blocks, recent peaks and
cloud growth at startup, at timing and phase boundaries, every 100 steps
and when the point count changes. Instead of holding back a fixed 5 GiB,
it reserves room for each phase's forward/backward work, topology changes,
temporary spikes and saves. It prioritizes `full cloud, no recompute` (keep
distortion activations for backward). Cache budgets shrink under pressure
and recover gradually after peaks. These estimates cannot guarantee a fit.

Logs distinguish `initial` (before distortion), `joint`, `pose-frozen`
(after step 7,000) and `final` (from step 15,000). When pose or distortion
training ends, the primary moves the corresponding Adam state to host RAM,
not the rendering weights. It also moves densification statistics to host
RAM when growth stops. The peer doesn't keep these statistics. Resume
memory-maps even older CUDA-tagged saves on CPU. Only the rendering weights,
active optimizer state and still-needed growth buffers go to the GPU;
frozen moments stay on CPU without a round trip through VRAM.

In dual mode each view has **one persistent cache owner** for both RGB
and loss targets. If both sampled views belong to the opposite T4, `auto`
swaps which GPU renders each one. Same-owner pairs keep their original
assignment and one GPU uses a temporary copy from the host. This rule
also works with prefetch off and never changes the sampler or pair order.
With one T4 the whole scene is eligible. A compact RGB hit skips PNG
decoding and host transfer; the GPU converts the original bytes to FP32.
Alpha masks are preserved. After 10 warmup steps, spare capacity beyond
each GPU's RGB share can hold fixed FP32 targets: SSIM means and variances
for real views and frozen AlexNet features for generated views. A hit skips
two convolutions or one LPIPS target pass. Predictions still backpropagate
normally. These targets never move between GPUs or enter checkpoints.
Under pressure each device evicts targets before images and can recompute
distortion in 262,144- or 131,072-point chunks independently. On resume,
each cache starts empty. The shared CPU RGB cache remains capped at 2.25 GiB.

For the original memory policy (131,072-point chunks, host-only image cache),
use this last line in the cell. Use it on a subsequent resume if auto mode
runs out of GPU memory. Neither setting changes `train.yaml`, the prepared
scene hashes or the three milestone saves. Changes
to point chunking can slightly change FP32 reduction order.

```bash
SPARSECAM4D_TRAIN_MEMORY=conservative bash /kaggle/temp/launch-t4.sh --kaggle
```

**Compare on hardware:** leave any running job alone. On separate future
runs, restore the same saved scene and checkpoint (for example step 7,000)
with the same GPU count. Run once with `auto` and once with `conservative`.
Both modes keep the communication improvements. Check `Gaussian training:
2 device(s), 2 views per step, one scene` and `Replica SH coefficients and
Adam state match`. After 10 warmup steps, `Gaussian throughput` reports
50 steps timed across both GPUs, then per-device PyTorch peak allocated and
reserved GiB. In `auto`, each line also shows cache used/budget, target
storage, estimated demand, and RGB, SSIM and LPIPS hits/misses for that
window. The peaks exclude non-PyTorch allocations and aren't whole-job peaks.

Compare matching **distortion-active** windows such as 7,011–7,060, not
the initial 11–60 before distortion starts. The trainer repeats the
measurement every 1,000 steps, independent of the save schedule. Later matching
windows show the effect of a warm image cache. Check point counts, SH
degree and cache hits: densification and PCIe traffic can change throughput.
**VRAM isn't pooled and speedup isn't guaranteed.**

### Dual T4 performance controls

For new scenes the normal cell uses CUDA projection when available, one
batch of read-ahead with staged GPU uploads and adaptive Wan tiles. The other controls are
opt-in. Set these variables before `bash ... --kaggle` or the Linux launcher:

| Variable | Default | Alternatives |
|---|---|---|
| `SPARSECAM4D_PROJECTION` | `auto` | `cpu` for NumPy; `cuda` to require tensor projection without CPU fallback |
| `SPARSECAM4D_VGGT_EDGE` | `518` | `672` for more geometry samples, not a larger training image |
| `SPARSECAM4D_WAN_TILE` | `auto` | `256` to keep the original VAE tile size |
| `SPARSECAM4D_WAN_PRECISION` | `fp32` | `fp16` for the transformer's feed-forward matrix multiplies only |
| `SPARSECAM4D_PREFETCH` | `1` | `0` disables both CPU read-ahead and GPU staging |
| `SPARSECAM4D_COMPILE` | `0` | `1` to compile the fixed-resolution real-view SSIM loss |
| `SPARSECAM4D_OVERLAP` | `0` | `1` to start large peer gradient copies during backward on two GPUs |

For example, this **new-scene** cell tries the higher geometry resolution
and the experimental compute paths together. For comparisons, change one
option at a time. Do not launch a second job beside a running one.

```bash
%%bash
set -euo pipefail
mkdir -p /kaggle/temp
curl -fsSL https://raw.githubusercontent.com/jiaweit2/sparse-cam4d/dual-t4/launch.sh -o /kaggle/temp/launch-t4.sh
export SPARSECAM4D_VGGT_EDGE=672 SPARSECAM4D_WAN_PRECISION=fp16
export SPARSECAM4D_COMPILE=1 SPARSECAM4D_OVERLAP=1
bash /kaggle/temp/launch-t4.sh --kaggle
```

**Preprocessing is tied to the scene.** `capture.json` records `projection`,
`vggt_edge`, `wan_tile` and `wan_precision`. Resume and restore use the saved
values unless you explicitly set a conflicting value, in which case they
stop. Unset conflicting variables or start a fresh scene. Missing fields in
older 720p scenes mean CPU projection, 518, fixed 256 and FP32 respectively.
Receipts stay unchanged. The last three switches in the table can change
on resume without regenerating views.

* VGGT logs the device, geometry and projection backend. For 16:9 footage,
  672×378 replaces 518×294 for pose and depth only. This costs more VRAM
  and is not guaranteed to improve geometry. GPU projection back-projects
  all source pixels and resolves visibility in chunks; nearer untrusted
  surfaces still occlude farther ones. `auto` retries the entire timestamp
  on CPU on projection OOM, not a failed VGGT inference. Rounding at pixel
  boundaries can differ between backends.
* Wan logs the actual tile size per GPU after loading. `auto` selects 256,
  320 or 384 pixels and retries a failed larger VAE operation at 256 on CUDA
  OOM. The smaller size then stays in use on that worker. Tiling can affect
  generated pixels. Selective FP16 leaves attention, normalization, residuals,
  text encoding, VAE and scheduler math in FP32. Nonfinite predictions trigger
  a logged FP32 replay using the same noise and conditioning. Finite results
  may still differ; inspect generated regions. No option replaces trusted RGB.
* Training logs the active switches. Read-ahead uses only the next already
  sampled batch within the epoch. In `auto`, a background worker stages
  misses from pinned host memory on each GPU's transfer stream. The render
  stream waits for the corresponding copy. With no cache budget or in
  `conservative` mode, only CPU read-ahead runs. A staging OOM drops that
  GPU's cache and retries on demand. SSIM compilation has a startup cost and can
  change FP32 rounding; compiler failures are logged and fall back to eager.
  Overlap uses dedicated CUDA streams for large non-SH gradients; the owner
  waits before reduction. Sparse SH exchange and replica checks are unchanged.
  Driver staging, PCIe contention and compiler overhead can outweigh any gain.

## Download models only (optional)

Save [download_models.py](download_models.py) from this revision on Ubuntu
and run this **in the folder containing that one file**:

```bash
python3 download_models.py
```

No checkout, packages, GPU, videos or training are needed. This uses Python
3.8+ and HTTPS to fetch **25 files (40.12 GB)**: the 5B Diffusers model
including UMT5, tokenizer and VAE, the rank-64 iteration-1600 adapter and
settings, VGGT and Torchvision AlexNet for the training loss. It does not
download the duplicate native LoRA, install the training environment or
start training. `python3 download_models.py --list` previews paths and sizes.

The downloader and training share `~/.cache/sparsecam4d/models` across
checkouts. Use the same Linux user and persistent disk. To choose another
location, set `export SPARSECAM4D_MODEL_DIR=/absolute/persistent/path`
before **both** commands. Rerun the same command after an interruption:
it resumes `.part` files where supported and verifies SHA-256 before reuse.
If verification fails, move the indicated file aside and rerun. A complete
model cache needs no model downloads, though training still needs the code,
dependencies and toolkit.

## Train from videos (Ubuntu, one Tesla T4)

**One bundled Cookie scene:** use a separate checkout from `main`.
In Bash on the T4 host:

```bash
git clone --single-branch --branch dual-t4 https://github.com/jiaweit2/sparse-cam4d.git "$HOME/sparsecam4d-t4"
cd "$HOME/sparsecam4d-t4"
bash launch.sh 4DGS/cookie_01_jumps
```

This uses all 132 frames from each of five real cameras, generates four
intermediate views and trains one native 4D Gaussian scene for 30,000 steps.
Substitute `4DGS/cookie_02_spin` or `4DGS/cookie_03_toy` for the other Cookie
recordings. The checked-out launcher only runs `dual-t4`;
it does not switch branches or fetch updates.

**Colab:** select a T4 runtime and start with an idle GPU. Use local Linux
disk for the checkout, builds and memory-mapped models. Check free space
before starting. Colab local files disappear when the VM is recycled. To
resume on a new runtime, preserve the entire scene directory, including
stage markers and `.sha256` files, and restore it and the checkout
at the same absolute paths. A checkpoint alone is not enough. See
[host requirements](#host-requirements) below.

**Your own videos:** upload them to `~/4DGS` and run from the checkout:

```bash
bash launch.sh ~/4DGS
```

**Without a checkout:** for recordings already at `~/4DGS`, download the
T4 launcher and run it. For recovery append `--resume` after `~/4DGS`.

```bash
curl -fsSL https://raw.githubusercontent.com/jiaweit2/sparse-cam4d/dual-t4/launch.sh -o "$HOME/launch-t4.sh"
bash "$HOME/launch-t4.sh" ~/4DGS
```

**Results:** `~/4DGS-results-t4/<scene>/model/chkpnt30000.pth` for each scene.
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
recordings and refuses existing scene outputs unless you pass `--resume`. To use
a fresh results parent, append a second path, e.g. `bash launch.sh ~/4DGS ~/new-results`.

### Checkpoints and resume after an interruption

Training saves model checkpoints without rendering videos. Completion
requires the verified 30,000-step checkpoint, not an MP4. [render.py](render.py)
remains a separate, manual tool.

To continue a matching 720p run, rerun the same command with **`--resume` last**:

```bash
cd "$HOME/sparsecam4d-t4"
bash launch.sh 4DGS/cookie_01_jumps --resume
```

For a batch with a custom results parent, use `bash launch.sh ~/4DGS ~/new-results --resume`.
Keep the original paths, recordings, options, and complete scene folders on persistent
disk. The launcher checks the recording and prepared data hashes, skips completed
scenes and finished preprocessing stages, and starts any remaining scenes in the
batch. An interrupted projection or Wan stage restarts **that stage**, not an
individual window. If all remaining scenes are ready to train, no Wan or VGGT
weights are needed. If nothing was extracted yet, use the original fresh command.
`capture.json` keeps the source dimensions in `size` and records the fitting
profile as `"capture_size": [1280, 720]`. A missing or different profile,
including 480p, requires a new output directory without `--resume`, e.g.
`bash launch.sh ~/4DGS ~/4DGS-results-t4-720p`. Keep the old scene intact;
editing its manifest would invalidate the stage hashes.

Under each scene's `model/`, **`chkpnt7000.pth`, `chkpnt15000.pth` and
`chkpnt30000.pth`** are the only model saves. Keep their `.sha256` receipts.
On a new run interrupted before 7,000, training restarts at step 1 using
the prepared scene. After that it resumes at 7,001 or 15,001 from the last
verified checkpoint. A verified 30,000-step result needs no more training.

The launcher also accepts existing `recovery-<step>.pth` saves from matching
720p scenes, but no longer writes or prunes them. It skips incomplete or
corrupt saves, restores the optimizer, distortion fields, poses, sampler and
random states from the newest verified save, then continues on the next
iteration. If checkpoints exist but none validate, the launcher stops
rather than silently restarting. Legacy runs without recovery metadata require
a fresh output path; GPU kernels need not reproduce bit-identical results.

### Host requirements

Use x86-64 Ubuntu 22.04 or 24.04 with a working
NVIDIA driver for CUDA 12.4 (550.54.15 or newer recommended), Bash, curl, HTTPS access
and a **16 GB NVIDIA Tesla T4** (Turing SM 7.5; typically 15,360 MiB visible).
Preflight checks each selected GPU for SM 7.5, at least 14.5 GiB total
and 13.5 GiB free per device. The launcher targets about 15 GiB of host RAM by mapping
checkpoints from disk and limiting the training image cache.
**T4 peak RAM, VRAM, runtime and output quality have not been measured.**
The memory checks do not guarantee a scene will fit or finish in a Kaggle or Colab session.
Leave headroom for CUDA builds, model activations and Gaussian growth. Store
models and results on disk, not a RAM-backed filesystem. Budget **at least
80 GB free** for the environment, caches and about 41 GB of model files,
**plus space for all scenes' images, projections and checkpoints**.

Outside Kaggle mode the [launcher](launch.sh) uses apt as root or via sudo **only for missing** `git`, `python3`,
`python3-venv`, `build-essential` and `ca-certificates`. It starts with
`/usr/bin/python3` even if Conda is active. The standalone download maintains
a dedicated clone of `dual-t4` at `~/.sparsecam4d-launcher-t4`,
only fast-forwards a clean managed clone and leaves other checkouts alone.
The Dual T4 and `main` workflows share only the [model cache](#download-models-only-optional),
not the build directory or default results.
Use a writable checkout path without spaces for CUDA builds.

No preinstalled CUDA toolkit, Conda, FFmpeg CLI or COLMAP is required. The
launcher does not install or change the driver. First run needs internet
access to GitHub, PyPI, NVIDIA, Hugging Face and PyTorch's download host.
The model downloader uses public HTTPS endpoints on Hugging Face and
PyTorch's download host. Review the original
project and weight licenses, including [VGGT's noncommercial terms](https://huggingface.co/facebook/VGGT-1B).

**Recording requirements.** Use the same constant frame rate, start, frame
count and displayed resolution, square pixels, and at least two frames.
MP4, MOV, MKV, AVI, M4V and WebM containers with one decodable video stream
are supported. Keep cameras, zoom and focus fixed; avoid fisheye distortion,
digital stabilization and a blurry first frame. The wrapper checks decoded
timing and dimensions, **not** whether the action is in sync. Trim or
synchronize recordings before running. It will not guess offsets, drop
frames to match the shortest clip, or switch generators on failure.

### Experimental novel views

**Wan is not camera-aware.** The projection, not a text prompt or a generated
video trajectory, defines each view. VGGT estimates the fixed rig once and
predicts depth from all real cameras **at each timestamp**. The wrapper aligns
depth scale to the original baselines, unprojects the simultaneous RGB images,
then projects into each interpolated camera with its own pose and intrinsics.
A target-space z-buffer resolves occlusions. The alpha channel in
`preprocess/time_*/projected/*.png` marks the nearest high-confidence samples
that will be copied unchanged. A target with less than 20% coverage stops the run.

Only holes and low-confidence regions use the generated RGB. The wrapper
seeds holes from nearby observed pixels in the same frame and encodes the
**entire projected clip for one camera**. It uses the adapter's four
full-sequence Flow-UniPC steps (shift 5, scale 1, no classifier-free guidance).
Fully observed patches stay fixed. Mixed regions get the projected latent
back at every step in proportion to their observed coverage. The wrapper
then restores every trusted pixel exactly. Real anchors are never regenerated.

**The adapter was published for text-to-video, not masked refinement or
camera control.** The four-step schedule starts near pure noise, so unseen
areas can contain invented content. Depth errors, thin objects, reflections and
poor overlap can cause ghosts or incorrect occlusion. Completed regions
can flicker, disagree across cameras or bias training. Inspect the projections
and `diffusion/` images before treating reconstructed details as observations.

### Optional: Python entry point

From a writable Git clone with the host prerequisites already installed,
`python3 run.py 4DGS/cookie_01_jumps` writes to `output/cookie_01_jumps`; `--output`
sets the **exact** new scene path. Add `--batch` to accept either layout
and treat `--output` as the **parent** of the scene directories instead.
`--check-input` performs only the CPU decode/timing check, with no model downloads.
For recovery, repeat your training command with `--resume`, including the original
`--frames`, `--views-per-gap` and output options if used.
Quote video and results paths with spaces.

By default the wrapper processes **all frames**, with `--views-per-gap 1`.
`--frames` selects an exact prefix, not a sampling interval.
More frames also increase training memory and disk use.

### What runs automatically

1. Bootstrap a private Python 3.11 environment and PyAV decoder, validate and
   extract the videos. Install the [locked Linux dependencies](preprocess/video.lock),
   initialize only VGGT at its Git pin, verify local NVIDIA
   compiler/runtime/header archives by SHA-256, and build `simple-knn` and the
   project's JIT rasterizer for SM 7.5. Existing installs and downloads are reused.
   `.sparsecam4d/` holds the `wan22-5b-t4-env` environment, toolkit and extension
   cache. Model files live separately in the [shared cache](#download-models-only-optional).
2. Verify or fetch the pinned models with the same downloader. Record the
   [5B conversion](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B-Diffusers/tree/b8fff7315c768468a5333511427288870b2e9635)
   and adapter revisions in `capture.json`. Memory-map VGGT, transfer only the
   model parts needed for pose and depth in FP32, and build `vggt.ply` from the first
   synchronized images. Missing or incompatible assets stop the run.
3. Fit each original frame inside **1280×720** without cropping or changing
   aspect ratio or cadence. For 16:9 recordings, real images, virtual RGB
   projections, masks and training targets are all 1280×720. VGGT uses
   a 518-pixel long edge by default; its intrinsics are scaled back to
   the fitted images. For Wan only, edge-pad to multiples of 32 (1280×736,
   not cropped to 704) and repeat the final frame to reach `4k+1` frames.
   The 48-channel VAE compresses space by 16 and time by 4.
   Clips span at most 17 frames, sharing the previous completed endpoint.
   Drop padding and write each timestamp once. UMT5 reads mapped BF16 weights
   on the CPU, looks up the prompt tokens there and runs one encoder block
   at a time in FP32 on the GPU, once per refinement worker per scene.
   It is released before loading the transformer. Wan validates all 300 LoRA
   pairs and fuses them layer by layer without changing the cached files.
   The transformer and VAE stay on the GPU across clips and cameras, storing
   large projections and convolutions in FP16 but computing in FP32 by default. Attention
   uses native PyTorch efficient kernels when available. The math fallback
   splits large queries to bound each score matrix, keeping every key and
   value across the clip. The VAE blends 256–384-pixel tiles with 64-pixel
   overlap, preserving the full timeline per tile. Rounding and tiling can
   change generated pixels relative to the 4090 workflow; trusted pixels
   are restored unchanged after removing the padding.
4. Write `capture.json`, `images/`, `preprocess/time_*/diffusion/`,
   `sfm_transforms_extend.json` and `train.yaml` under the scene directory.
   Run `train.py` with pose optimization and real/generated supervision.
   The trainer caches up to 2.25 GiB of decoded RGB bytes in host RAM.
   All 1,836 Cookie Toy views at 720p would take about 4.73 GiB as RGB
   bytes, so misses are read on demand, never dropped. The [training memory
   policy](#kaggle-notebooks-cookie-toy-on-one-or-two-t4s) adapts image and
   loss target caching and distortion chunking per GPU. Each render uses the entire cloud,
   with two views per optimizer step. Video training captures real-view
   point and time gradients during normal backpropagation rather than
   running a second rasterizer backward. Collection stops at iteration
   15,000 or while the 600,000-point limit is reached.
   With depth, flow, motion and lifespan losses off, the one-pass video
   rasterizer skips auxiliary images and their gradients. It still sorts by
   depth and tracks visibility and transmittance for RGB blending.
   Camera gradients run only for trainable
   inputs, so pose updates stop after step 7,000. Cached opaque RGB targets
   skip all-ones mask operations; actual alpha masks still weight the losses.
   VGGT, Wan and training run in separate processes. This workflow skips
   RoMa and held-out benchmark evaluation.
   Training logs and optimized poses are under `model/log/` and `model/pose/`.

On failure, fix the reported error before resuming. To **start over** on just one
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
- [Wan2.2](https://github.com/Wan-Video/Wan2.2) and [Diffusers](https://github.com/huggingface/diffusers) — temporal refinement of projected views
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
