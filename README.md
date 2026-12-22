# SparseCam4D: Spatio-Temporally Consistent 4D Reconstruction from Sparse Cameras

### [Project page](https://inspatio.github.io/sparse-cam4d/) | [Paper](https://arxiv.org/abs/2603.26481)

> **[SparseCam4D: Spatio-Temporally Consistent 4D Reconstruction from Sparse Cameras](https://arxiv.org/abs/2603.26481v1)**,
> Weihong Pan, Xiaoyu Zhang, Zhuang Zhang, Zhichao Ye, Nan Wang, Haomin Liu, Guofeng Zhang
> **Zhejiang University**, **Inspatio Research**
> **CVPR 2026**

This fork of [SparseCam4D](https://github.com/inspatio/sparse-cam4d) trains
**one native 4D Gaussian scene per recording folder**. New video runs default
to **`real`**: use the synchronized recordings and VGGT-1B initialization,
without generating virtual videos. This avoids invented training targets,
but cannot recover surfaces the cameras never saw.

For overlapping rigs, `consensus` adds only corroborated projections.
`direct` trains the same reconstruction, then checks real-camera texture
against frozen renders before adjusting base color. Neither uses diffusion.
The experimental `wan` and `wan-enhanced` modes explicitly opt into
[Wan2.2 TI2V-5B](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B-Diffusers)
with the [Perflow-Shuai NonAR DMD four-step LoRA](https://huggingface.co/Perflow-Shuai/Wan2.2-5B-NonAR-DMD-4Step-LoRA-r64-iter1600/tree/3e23ff0e949cec32c3dce7213fc55e182c9f142c).
See [how the modes screen texture](#experimental-novel-views). Resuming keeps
the saved mode, even for older Wan scenes.

## Download models only (optional)

The launcher fetches the required weights automatically. `real`, `consensus`
and `direct` need only VGGT (5.03 GB). To prefetch it, save
[download_models.py](download_models.py) on Ubuntu and run it in that folder:

```bash
python3 download_models.py --vggt-only
```

No checkout, packages, GPU, videos or training are needed. Add `--list` to
preview paths and sizes. **Without `--vggt-only`** the standalone downloader
still fetches the full Wan preset with Python 3.8+ and HTTPS:
**25 files (40.12 GB)**: the 5B Diffusers model
including UMT5, tokenizer and VAE, the rank-64 iteration-1600 adapter and
settings, VGGT and Torchvision AlexNet for perceptual supervision. It does not
download the duplicate native LoRA, install the training environment or
start training.

The downloader and training share `~/.cache/sparsecam4d/models` across
checkouts. Use the same Linux user and persistent disk. To choose another
location, set `export SPARSECAM4D_MODEL_DIR=/absolute/persistent/path`
before **both** commands. Rerun the same command after an interruption:
it resumes `.part` files where supported and verifies SHA-256 before reuse.
If verification fails, move the indicated file aside and rerun. A complete
model cache needs no model downloads, though training still needs the code,
dependencies and toolkit.

## Train from videos (Ubuntu, one RTX 4090)

New runs use **1280×720 for 16:9 footage and 30,000 training iterations**.
Real frames, projected views, Wan completions and 4DGS training targets use
the same resolution. Other aspect ratios fit inside 1280×720 without cropping
or stretching. Use originals at 720p or higher for detail: enlarging a
lower-resolution recording cannot recover what the camera did not capture.

**Only the bundled `pp_02_back_to_mat` scene:** from the root of a fresh
clone of this fork, run this one command in Bash on the GPU host:

```bash
bash launch.sh 4DGS/pp_02_back_to_mat
```

This uses the five included videos and writes
`~/4DGS-results/pp_02_back_to_mat/model/chkpnt30000.pth`. No other scene is
trained. The checked-out launcher runs **that checkout**, including on a feature
branch. It does not switch to `main`.

**Four-camera PP02 comparison (02–05).** Use this instead of the five-input
command above to cover the wider of the two consecutive four-camera subsets.
Stage just those four recordings in a **new** directory, leaving the originals
and camera 01 untouched. Keep the directory and links in place for resume.

```bash
mkdir "$HOME/pp02-02-05" &&
  ln -s "$PWD"/4DGS/pp_02_back_to_mat/pp_02_back_to_mat_0[2-5]_*.mp4 "$HOME/pp02-02-05/"
```

**Recommended PP02 run**, from this checkout on the GPU host:

```bash
unset SPARSECAM4D_VIRTUAL_SUPERVISION
SPARSECAM4D_CAMERA_PATH=arc150 bash launch.sh ~/pp02-02-05 ~/pp02-real
```

After interruption, use `bash launch.sh ~/pp02-02-05 ~/pp02-real --resume`.
The final checkpoint is `~/pp02-real/pp02-02-05/model/chkpnt30000.pth`.
For a **separate** measured-projection control, keep the same four inputs,
frame schedule, grid and training budget:

```bash
SPARSECAM4D_CAMERA_PATH=arc150 SPARSECAM4D_VIRTUAL_SUPERVISION=consensus bash launch.sh ~/pp02-02-05 ~/pp02-consensus
```

`real` has no virtual cameras. The four virtual modes interpolate eight poses inside each of three gaps:
**4 real + 24 virtual**, or 2,736 virtual images for 114 frames. This is
an open arc, not a 360° orbit. The wrapper reports the horizontal span
estimated from the current calibration. It interpolates azimuth, elevation,
framing and apparent scale relative to the estimated focus, never adds coverage past
the endpoints and rejects an unsupported rig or a span above 150°. The input
folder determines the camera selection; the launcher never silently drops a view.
The [PP02 holdout](#pp02-camera-03-holdout-no-training) found too little
overlap for `direct` or either Wan mode. Do not lower their coverage gate.

For a short input check and a separate reduced-video trial:

```bash
python3 run.py ~/pp02-02-05 --check-input --frames 20
SPARSECAM4D_CAMERA_PATH=arc150 python3 run.py ~/pp02-02-05 --frames 20 --output ~/pp02-trial
```

Only the first command is CPU-only. The second uses 20 real frames per
camera and still runs all 30,000 training steps. Check `calibration.json`,
camera order, overlap, actual action timing and sharpness. A short prefix
may miss later motion.

**Your own videos:** upload them to `~/4DGS` and run from the checkout:

```bash
bash launch.sh ~/4DGS
```

**Without a checkout:** use this command **only after the reconstruction-first
launcher is on `main`**. An older `main` can still start Wan by default.
Until then, run `bash launch.sh` from the checkout containing these changes.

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
the models, then calibrates, optionally projects views and trains each scene in folder
name order for **30,000 iterations**. It shares the environment and pretrained
weights, not the trained scenes. It stops on the first error, never edits the
recordings and refuses existing scene outputs unless you pass `--resume`. To use
a fresh results parent, append a second path, e.g. `bash launch.sh ~/4DGS ~/new-results`.

### Two T4 GPUs: PP02 smoke and production

Use a checkout containing the native dual profile on Linux with exactly two
visible Tesla T4s (SM 7.5). Each must report at least 14 GiB total and 13.5 GiB
free. Memory is **not pooled**. Use the four-camera `~/pp02-02-05` directory
staged above, and put the checkout, model cache and scene outputs on disks with
room for the [model downloads](#download-models-only-optional), build and
intermediate images. The model cache takes 5.03 GB without Wan, 40.12 GB
for the full Wan preset. The native entry
point requires Python with pip, Git, GCC/G++ 9–13 and an NVIDIA driver compatible
with CUDA 12.4. It installs a private Python environment and CUDA toolkit;
it does not change the notebook environment.

```bash
export SPARSECAM4D_GPU_PROFILE=dual-t4
export SPARSECAM4D_CAMERA_PATH=arc150
unset SPARSECAM4D_VIRTUAL_SUPERVISION
python3 run.py ~/pp02-02-05 --check-input --frames 17
```

This checks decoding and timestamps on CPU. For a **short real-only training
and render check**, use the [PP02 reconstruction baseline](#pp02-real-only-reconstruction-baseline)
below, not `--frames` (which still trains for 30,000 steps).

**Optional Wan smoke only:**
`--smoke` requires explicit `wan-enhanced`, not `real`, `consensus` or
`direct`. It is not a prerequisite for training. Expect the current PP02
rig to stop at the [coverage gate](#pp02-camera-03-holdout-no-training)
before generation. The inline override below does not change subsequent runs.

```bash
SPARSECAM4D_VIRTUAL_SUPERVISION=wan-enhanced python3 run.py ~/pp02-02-05 --smoke --output ~/pp02-t4-smoke
```

This runs the **actual** 17-frame Enhanced pipeline (24 virtual poses, 408 virtual
images, no camera downsampling), then four trainer iterations with a one-step
warmup. Step two pairs a real frame with a same-time virtual view containing
**both measured pixels and admitted Wan texture**. It prefers moving texture,
falling back to static texture. If none qualifies, smoke fails rather than
reporting success on measured pixels alone. The trainer isolates the generated
pixels' contribution to the Gaussian base-color (DC) gradient and requires it
to be finite and nonzero. It also checks a distortion-field gradient, finite
losses and gradients, and three actual Adam updates.

The launcher checks `model/smoke.json` for the prepared scene digest, step
count, finite results, both GPUs' peak allocations and the step-two `wan`
counts (`measured_pixels`, `static_pixels`, `moving_pixels`,
`generated_dc_nonzero`). Receipts without this proof do not pass. This
exercises both generation passes and the training path; it is **not** a
quality evaluation or a trained checkpoint. Smoke refuses `--batch`, `--resume`, `--check-input`
and frame limits other than 17. Repeat in a new directory, not the old one.

To train on the real cameras, keep `dual-t4` and `arc150` as above. Only
use the second command to recover a production run:

```bash
python3 run.py ~/pp02-02-05 --output ~/pp02-t4
python3 run.py ~/pp02-02-05 --output ~/pp02-t4 --resume
```

This uses every input frame and the normal 30,000 steps. The final checkpoint
is `~/pp02-t4/model/chkpnt30000.pth`. For a matched control, set
`SPARSECAM4D_VIRTUAL_SUPERVISION=consensus` and use a separate output
directory. Do not change the GPU profile
on resume. Existing captures without a profile are single-GPU captures.

FP32 VGGT runs on both cards over contiguous timestamp ranges. They use one
time-zero scale reference, one fixed calibration and one virtual color model.
Each worker reads a neighboring frame across the split for depth checks but
only writes its own timestamps. `real` needs only the first VGGT prediction.
Only for Wan generation, one process keeps the checked FP16 Wan transformer on
GPU 0 and the FP32 VAE on GPU 1. It streams UMT5 blocks in FP32 before loading
those models, probes memory-efficient attention and preserves full attention
context. Neither card needs to hold all model weights at once.

During training, GPU 0 renders a real anchor while GPU 1 renders its real or
same-time virtual partner. Both views contribute to **one** optimizer on GPU 0;
only real views supply densification statistics. The batch size and step count
do not double. Each GPU budgets its own image cache and transient workspace.
Check the per-device view counts, peak allocations and cache reports in the log.

### PP02 real-only reconstruction baseline

Run [the bounded evaluator](scripts/pp02_real.py) from the checkout on two
T4s. It reads the bundled videos directly. Use a **new** output directory:

```bash
SPARSECAM4D_GPU_PROFILE=dual-t4 SPARSECAM4D_VIRTUAL_SUPERVISION=real \
SPARSECAM4D_CAMERA_PATH=linear SPARSECAM4D_VGGT_EDGE=518 SPARSECAM4D_PROJECTION=auto \
python3 -m scripts.pp02_real ~/pp02-real-eval
```

This installs the native core runtime and fetches only VGGT weights. The
four-camera rig uses frames **0–43** and the same early calibration checks
as the projection holdout. If the fit is rejected, the original VGGT poses
remain in use; check `calibration.accepted`, `reason` and `pair_counts` in
`control.json`. Camera 03 is absent from both the frame-45 initialization
cloud and all 27 training images (02, 04 and 05 at **45–53**). There is no
virtual trajectory, generation, appearance transfer or coverage requirement.
The 20% gate for `direct` and Wan is unchanged.

The native trainer runs **401 real pairs, 400 Adam updates** before any
densification or pose optimization. It renders the fixed camera-03 pose at
all nine matching times before and after fitting. This is a short baseline,
not convergence, a Wan smoke test or a resumable checkpoint.

* `control.json` records the initial point cloud hash, real/virtual view
  counts, nonzero finite DC gradients before reduction and peak memory per
  GPU, Adam updates, changed base colors and per-frame opaque pixel counts
  (alpha at least 0.95, **not** corroboration).
* `predictions.npz` contains both RGB clips. Only after they are saved does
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
a short reconstruction baseline, not a comparison against Wan or direct
texture.

### PP02 camera-03 holdout (no training)

Use [the bounded diagnostic](scripts/pp02_holdout.py) to screen projection
support **before** a training run. It reads the bundled recordings directly.
For a standalone `direct` check on a two-T4 host (Torch 2.6.0 / CUDA 12.4),
without Wan or the training extensions:

```bash
git submodule update --init --checkout -- preprocess/submodules/VGGT
uv venv --python 3.11.13 .sparsecam4d/holdout
uv pip install --python .sparsecam4d/holdout/bin/python -r preprocess/video-core.in -c preprocess/video.lock
export PYTHONPATH="$PWD/preprocess/submodules/VGGT"
export SPARSECAM4D_GPU_PROFILE=dual-t4 SPARSECAM4D_CAMERA_PATH=arc150
export SPARSECAM4D_VGGT_EDGE=518 SPARSECAM4D_PROJECTION=auto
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

To test Wan separately, install `-r preprocess/video.lock` in the same
environment, use `SPARSECAM4D_VIRTUAL_SUPERVISION=wan-enhanced` with
`HF_ENABLE_PARALLEL_LOADING=0 DIFFUSERS_ATTN_BACKEND=native`, and add `--wan`.
Before downloading or running Wan (at most 21 calls), `three_source.subject_support_upper_bound`
in `report.json` must allow at least 512 subject pixels in five frames,
512 spatial edge pairs and 512 same-pixel consecutive-frame pairs. This
counts potentially verifiable static **or** moving hints in the fixed region,
not guaranteed admissions or measured improvements.

Read `report.json` and the support sheets, not just the exit status. With
`--wan`, the evaluator compares accepted texture and its projected reference
on the same pixels against camera 03. It checks RGB, edges and temporal drift
on the moving subject and quiet background, plus one-frame timing offsets on
the subject. `NO-GO` includes insufficient evidence and geometry-only runs;
inspect `reason` and the rejected poses. Even `REVIEW ONLY` is a short
generation check, not a rendered 4DGS quality comparison or training approval.

### Geometry and training options

The usual command enables **automatic CUDA projection and next-batch
read-ahead**. To try the higher-detail geometry grid and concurrent target
computation on a **new** scene:

```bash
SPARSECAM4D_VGGT_EDGE=672 SPARSECAM4D_CONCURRENT_VIEWS=1 \
  bash launch.sh ~/4DGS ~/new-results
```

| Variable | Default | Behavior |
|---|---|---|
| `SPARSECAM4D_GPU_PROFILE` | `single` | Use `dual-t4` only for the [two-T4 workflow](#two-t4-gpus-pp02-smoke-and-production). Both cards must remain visible throughout. |
| `SPARSECAM4D_VIRTUAL_SUPERVISION` | `real` | `real` skips virtual views and distortion fields. `consensus` adds measured projections; `direct` adds a final verified real-color pass. `wan` generates temporal completions; `wan-enhanced` adds spatial generation and motion checks. |
| `SPARSECAM4D_CAMERA_PATH` | `linear` | `arc150` uses a calibrated, subject-centered open arc for four ordered inputs. `linear` interpolates centers and rotations between adjacent cameras. |
| `SPARSECAM4D_PROJECTION` | `auto` | Back-project and depth-test on CUDA in bounded batches when at least 1 GiB is free after VGGT, otherwise use the CPU reference. Set `cpu` or `cuda` to force either path. VGGT and Wan still require CUDA. |
| `SPARSECAM4D_VGGT_EDGE` | `518` | For 16:9 footage, `672` changes VGGT's grid from 518×294 to 672×378. It costs more memory and may improve depth detail; Wan and training still use 1280×720. |
| `SPARSECAM4D_PREFETCH` | `1` | Decode misses in CPU threads and, when memory permits, upload the next batch from pinned RAM on a separate CUDA stream. Set `0` to load on demand. |
| `SPARSECAM4D_CONCURRENT_VIEWS` | `0` | Single GPU only: set `1` to overlap the second view's uncached, frozen SSIM or (legacy Wan resumes only) AlexNet targets with the first view on a separate CUDA stream when memory permits. Dual T4 already renders the pair concurrently. |
| `SPARSECAM4D_COMPILE` | `0` | Legacy Wan resumes only: set `1` to compile the spatial AlexNet LPIPS loss head. The first use checks outputs and gradients against eager execution and logs a fallback if compilation or parity fails. |

`capture.json` records `gpu_profile`, `virtual_supervision`, `trajectory`, `views_per_gap`,
`vggt_edge`, `projection` and the new `video_policy: matched-v2`.
Keep the same GPU profile and leave geometry and supervision overrides unset
on `--resume` to reuse each scene's settings.
Conflicting overrides stop the launcher. You can change the three training
switches on resume. Compilation adds startup cost; compare the logged steps/s
and peak memory on your own hardware.

**Recovery:** `wan-enhanced` records `"wan_refinement": "spatiotemporal-v1"`;
explicit `wan` uses `appearance-v1`. Omitting the mode on resume always reuses
the saved policy, not the current default. Binary and graded masks are not interchangeable.
Existing scenes without `video_policy` keep their original trajectory, sampling,
normalization and initialization. `matched-v1` keeps its first-frame calibration
and uncorrected colors, including on interrupted preprocessing. `consensus-v1` keeps its binary mask only,
without the texture loss. Already prepared 720p scenes without `wan_refinement` in Wan
mode (including those without `virtual_supervision`) keep their original RGB
targets, LPIPS and checkpoint hashes on resume. Missing geometry fields mean
518 and CPU projection. Incomplete legacy Wan preprocessing cannot establish
multi-camera mask provenance and will not resume. To get masked Wan targets
or change modes, use a **fresh results directory** without `--resume`. Do not
edit the manifest or reuse old projections.

### Checkpoints and resume

**Moving from a lower-resolution run:** start in a new results directory, e.g.
`bash launch.sh ~/4DGS ~/4DGS-results-720p` without `--resume`. The launcher
preserves the input dimensions in `capture.json` as `size` and records the
fitting box as `"capture_size": [1280, 720]`. It rejects missing or different
profiles on resume, including old 480p scenes. It does not convert or
overwrite those images or checkpoints. Pretrained model files are reusable.

Training saves model checkpoints **without encoding video**. Only `direct`
adds frozen verification renders before the final save. Neither training nor
resume invokes the separate [render.py](render.py) tool.

To continue, rerun the same command with **`--resume` last**:

```bash
bash launch.sh 4DGS/pp_02_back_to_mat --resume
```

For a batch with a custom results parent, use `bash launch.sh ~/4DGS ~/new-results --resume`.
Keep the original paths, recordings, options, and complete scene folders on persistent
disk. The launcher checks the recording and prepared data hashes, skips completed
scenes and finished preprocessing stages, and starts any remaining scenes in the
batch. An interrupted single-GPU pass restarts **that pass**, not an individual window.
Enhanced mode hashes the original temporal completions separately from the
spatial proposals' selected targets and confidence. An interrupted spatial
pass reuses the temporal outputs. Once `spatial.sha256` validates, resuming
verification or rechecking masks needs no VGGT checkout, VGGT weights or Wan
weights. The launcher still runs `refine` to verify masks and finalize the
scene, then trains. As on a training-only resume, appearance supervision
still needs AlexNet. A mixed batch also loads any models its other scenes need.

For `wan-enhanced`, `prepared.sha256` distinguishes the combined verifier from
both original and motion-only masks, even when the PNGs are identical. Neither
older verifier compared temporal RGB directly to the camera hint; the original
also let generated holes affect motion scores. With no `model/` directory,
`--resume` rechecks either older version from the verified spatial stage
without rerunning Wan. Keep `spatial.sha256` and its inputs, including `temporal/`.
With an existing `model/`, the launcher warns and retains the saved masks and
checkpoint identity. Use a fresh output to apply both checks to such runs.

For **dual-T4 Enhanced production** keep `preprocess/wan-progress/` with the
scene. Within an interrupted generation pass, verified camera/window jobs
(temporal) or complete timestamps (spatial) restore the corresponding noise
generator state. A missing or corrupt receipt or output reruns that job.
Changed completed-stage inputs or calibration still fail the scene hash check.

The video trainer writes only **`chkpnt7000.pth`, `chkpnt15000.pth` and the
final `chkpnt30000.pth`** under each scene's `model/`. Keep their `.sha256`
receipts. Each file is published atomically. No rolling checkpoints are
created or pruned. Existing `recovery-<step>.pth` files from matching 720p
runs remain eligible for resume.

`--resume` skips corrupt or incomplete saves and continues after the newest
verified one, restoring the optimizer, distortion fields, poses, sampler and
random states. Work since that save is repeated. If a new run stops before
7,000 with no save, training restarts at step 1 using the prepared scene.
If saves exist but none validate, the launcher stops rather than silently
restarting. Legacy runs without recovery metadata require a fresh output
path; GPU kernels need not reproduce bit-identical results.

**Single-GPU host requirements.** Use x86-64 Ubuntu 22.04 or 24.04 with a working
NVIDIA driver for CUDA 12.4 (550.54.15 or newer recommended), Bash, curl, HTTPS access
and a free 24 GB GPU with BF16 support. The launcher targets hosts with about
15 GiB of system RAM by mapping checkpoints from disk and limiting the training
image cache. **Peak RAM, VRAM and runtime have not been measured on a 4090.**
Leave headroom for CUDA builds, model activations and Gaussian growth. Store
models and results on disk, not a RAM-backed filesystem. Budget **at least
80 GB free** for the environment, caches and full Wan preset
(45 GB for `real`, `consensus` or `direct`),
**plus space for all scenes' images, projections and checkpoints**.
For example, 210 frames from five cameras with four virtual views at 720p
represent about 5.59 GiB of uncompressed RGB and RGBA training targets.
PNG sizes vary with content. `direct` also stores compressed source
correspondences, hint RGB and depth per virtual image. Wan keeps projected and completed RGBA, guidance
images, sparse correspondence arrays, appearance masks and real-frame copies.
Enhanced mode also retains temporal RGBA and spatial agreement scores.
The four-camera preset generates six times as many virtual images as the
five-camera virtual preset. Budget extra disk and inference time accordingly.

The [launcher](launch.sh) uses apt as root or via sudo **only for missing** `git`, `python3`,
`python3-venv`, `build-essential` and `ca-certificates`. It starts with
`/usr/bin/python3` even if Conda is active. The standalone download maintains
a dedicated clone of this fork's `main` at `~/.sparsecam4d-launcher-wan22-5b`,
only fast-forwards a clean managed clone and leaves earlier launcher caches alone.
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

**Matched training.** All five modes use the same fixed rig and first
synchronized VGGT batch for initialization (up to 120,000 points), real-camera
normalization, seeds, frame schedule, resolution, batch size two, 30,000 steps
and 600,000 Gaussian budget. Constructing virtual distortion fields does not
advance the Gaussian time RNG. First-frame real views supply the validation
camera list; these are **not held out**. `real` needs no subsequent VGGT
predictions, projections, Wan, AlexNet or distortion fields.

**Fixed calibration (`matched-v2`).** Start from VGGT's first-frame rig. Use
15–20 evenly spaced synchronized times (15 fit + 5 validation for a full
PP02 recording). Require recurring mutual RootSIFT matches outside moving
patches. Reserve different times **and** exclude tracks within six pixels
of held-out locations across every pair. Fit one camera rig and triangulated
landmarks with robust sparse bundle adjustment, fixing camera zero's pose,
the first baseline length, principal points and focal aspect ratios.
Keep VGGT's original scale reference for every depth map.

Each adjacent pair needs at least 24 distributed fit and 10 held-out tracks.
Reject weak parallax, nearly planar support, excessive pose/focal changes or
an invalid requested arc. On the same unseen tracks the overall median
reprojection error must fall by at least 0.25 pixel **and** 10%; neither
median nor p90 may worsen by over 0.1 pixel overall, per pair or per camera.
Otherwise, including for clips shorter than 15 frames, retain the VGGT rig.
The selected rig stays fixed during generation. This check measures geometry,
not render quality. `calibration.json` records the original and selected
rigs, sample times, pair counts, decisions and any compared [median, p90]
errors in fitted-image pixels. Camera indices in this report start at zero.

Separate held-out checks can approve fixed RGB gains and offsets for the
virtual projection sources and spatial sweep endpoints. Only static
patches reprojecting within two pixels are eligible. Weak coverage, clipping,
unsafe changes or insufficient independent color improvement keep identity.
VGGT inputs, first-frame point colors, real training targets and recordings
are always uncorrected. The calibration report is included in recovery hashes.

**Consensus (also used by `direct` and both Wan modes).** VGGT supplies the initial rig and
predicts depth from all real cameras **at each timestamp**. The wrapper aligns
depth scale to the original baselines before comparing three frames. In static
neighborhoods (RGB spread at most 12/255, reliable neighboring depth within 2%),
an isolated depth jump beyond 8% loses its vote. Motion, depth boundaries and
unbracketed endpoints bypass this veto. No prior RGB or depth is copied forward.
Only reliable, depth-continuous interiors get bilinear depth upsampling. A
per-camera z-buffer locates the surface; back-projecting the target pixel
center into each source gives subpixel RGB. Reject footprints crossing
untrusted samples or depth edges rather than averaging through them.
Each camera contributes at most one frontmost sample per pixel. Even an
untrusted foreground blocks farther surfaces. At least two trusted samples
must lie within 2% of the nearest depth. If their spread exceeds 24 levels
in any 8-bit color channel, the pixel is rejected. Otherwise the target is
their mean RGB. Agreement cannot rule out shared depth or calibration errors.

Alpha in `preprocess/time_*/projected/*.png` is a training mask. Real views
keep full-frame L1 and SSIM. The geometry-bearing virtual objective uses
2% of the real L1 coefficient on measured pixels only, averaged over the
**entire** image after masking. Sparse masks
contribute proportionally less. The expected virtual fraction of all draws
is **half the mean observed area** across virtual images, including zeros.
Draws favor higher coverage, are spread along time and exclude empty masks.
Each virtual draw is paired with a simultaneous real frame; spare batches are
real-only. Epoch and offset replay the same pairs on resume. No generated area
counts toward this quota. Progress shows `PSNR=-` for a virtual
sample. `consensus` does not fill holes or download or run Wan, LoRA or AlexNet.

**Direct real-camera texture (opt-in).** For a rig with sufficient overlap:

```bash
SPARSECAM4D_VIRTUAL_SUPERVISION=direct bash launch.sh ~/4DGS ~/4DGS-results-direct
```

`direct` requires at least 20% measured pixels in **every** virtual frame.
Below that floor preprocessing stops. Use a fresh `real` or `consensus` run
instead of loosening the gate. With sufficient coverage, the reconstruction
is trained exactly as in `consensus`. Single-camera hints are separate from
the training images and sampler. Both the projection and prepared scene
hashes cover their `guidance/*.npz` files.

After the last training step, `direct` renders the frozen reconstruction at
the original virtual poses, without distortion. A same-time source hint needs
rendered opacity of at least 95%, depth agreement within 2%, and matching
RGB and local patches. Static hints must keep the same source point across
three times; moving ones need synchronized forward/backward tracks as below.
An adjacent virtual pose must agree on that point and motion class; a
conflicting neighbor vetoes it. Endpoints and unsupported holes never supply
targets. The **real hint**, not the rendered prediction, supplies the color.

The trainer streams one view at a time on the optimizer GPU, accumulating
confidence-weighted residuals before one capped adjustment to Gaussian base
color (DC, at most three 8-bit levels per channel). No later optimizer step
can feed this change into geometry, motion, pose, opacity, higher-order color
or distortion. Zero admissions leave the model unchanged. The final
checkpoint's `parameters[11]["sparsecam4d"]["direct_texture"]` records
`hints`, `static`, `moving`, `rejected`, `changed_dc` and the exact
`baseline_dc` tensor for comparison at identical poses and times. Resuming
an earlier milestone repeats the terminal pass; a verified final checkpoint
is not corrected twice.

**Temporal pass (both Wan modes).** To run only this generator, without
the enhanced spatial sweep or moving-texture supervision:

```bash
SPARSECAM4D_VIRTUAL_SUPERVISION=wan bash launch.sh ~/4DGS ~/4DGS-results-wan
```

Wan is not camera-aware: the same multi-camera projections define each
view and its observation mask. Wan requires at least 20% corroborated
coverage in every virtual frame. All views use the same source-frame windows
(0–16, 12–28, 24–40, …), shortened at the end. Each window starts from
the real projections at those timestamps, never a previous completion.
The windows share five frames of context. The earlier window supplies the
first three shared frames and the later window supplies the last two.
No generated motion is carried into the next window as evidence.

Only holes and low-confidence regions use generated RGB. A clean, single-camera
projection can supply a same-frame hint (`guidance/`); other holes use neutral
gray, not a nearest pixel from across an edge. Wan encodes the
**entire projected clip for one camera**. It uses the adapter's four
full-sequence Flow-UniPC steps (shift 5, scale 1, no classifier-free guidance).
Fully observed patches stay fixed. Mixed regions get the projected latent
back at every step in proportion to observed coverage plus one quarter of
hint coverage. Hints never freeze patches or count as observations. The wrapper
then restores every corroborated pixel exactly. Real anchors are never regenerated.

Virtual `diffusion/*.png` files contain the completed RGB plus the original
binary projection mask in alpha. To inspect generated detail, view the RGB
channels without compositing alpha (e.g. Pillow's `image.convert("RGB")`).

**Enhanced spatial pass (`wan-enhanced` only).** After the temporal pass, hold the source
frame index fixed and generate intermediate views between consecutive real
anchors, using their actual `images/` frames and each pose's same-time
projections. A gap gets a second sweep in reverse if the real optical axes
are over 60° apart or measured pixels plus hints cover less than half the
intermediate images on average. Compare proposals to both the independent
`temporal/` result and real hints, checking individual pixels and local
5×5 patches. Rejected areas keep the temporal RGB for inspection. Save the
selected RGB in `diffusion/`, with measured RGB and alpha restored exactly,
and spatial confidence in `spatial/`. Wan gets camera information through
the reprojected images and masks, not a learned camera-control input.

The two enhanced prompts are encoded together once per scene:

* **Temporal:** “Continuous real footage from a fixed camera. Preserve the subject's motion and timing, identity, clothing and background. Natural, stable fine detail.”
* **Spatial:** “A smooth camera sweep around a scene frozen at a single instant. Only the viewpoint changes. The subject's pose, expression, clothing and lighting stay fixed. Natural fine detail and parallax.”

Only a clean single-source hint can qualify generated detail. Before admitting
static or moving texture, the Enhanced verifier also compares the saved temporal
RGB **directly** to that same-time camera hint. The largest channel error must
be below 32 and its RMS over hints in the local 5×5 patch below 24. A spatial
proposal halfway between conflicting references cannot bypass this check.
The veto affects only the final `appearance/` masks, not the saved proposals.

Both neighboring timestamps and an adjacent virtual camera must support the
generated detail. Static candidates use the stationarity checks below.
For moving surfaces the verifier instead
checks optical flow against the real-derived image sequence and the final
generated sequence. Before estimating motion or comparing patches, it masks
unsupported pixels in both sequences so generated content in holes cannot
affect nearby motion scores. It needs textured support, at least 32 pixels
on each image axis, and visible movement in both directions from the center frame.
Forward/backward tracks and flow between the streams must agree within
0.8 pixel. Matching velocity alone is insufficient: the verifier also checks
the timing and the change in generated detail along each real track.
At the center time, both poses must still agree on the same z-tested source
point, color and motion class. First and last frames, padding, unsupported
regions, detected occlusions and conflicting matches get no generated loss.
These checks cannot guarantee that all hallucinations are rejected. Logs report
proposal, static, moving and rejection counts. Zero admission is possible.

Enhanced `appearance/` PNGs store two separate 8-bit confidence channels
(`LA`: stationary, moving), **not** transparency. They are disjoint from
the binary observation mask. After 3,000 steps the total L1 coefficients
relative to real L1 are **10–20% measured** (by observed area), **5–10%
static** and **2–5% moving** (by spatial, source-color and, for motion,
flow confidence). The extra measured weight beyond 2% and all generated
weights update only Gaussian base color. Generated pixels also use spatial
LPIPS at 0.02 times their graded coefficient. Both inputs are neutralized
outside the generated mask before feature extraction, and distances are
weighted before averaging over the full image. Sparse regions never get
renormalized to full strength.

**Explicit `wan` (temporal only).** A separate binary mask (`appearance/`)
marks only generated pixels on stationary, supported surfaces. The final
RGB must stay within 24/255 of real hints over three timestamps. The same
source camera pixel must win the depth test at all three times, with a
supported 3×3 neighborhood. Both hints and completions must remain within
12/255 of their center frame. An adjacent virtual pose must see the same
source point at that timestamp; its hint must agree within 24/255 and its
completion within 12/255. A conflicting match on either side vetoes the pixel.
Conflicts, unsupported holes, detected motion, occlusions, first/last frames
and padding get no generated loss. Logs report observed coverage per camera,
admitted vs candidate pixels and the sampler quota. Zero passing pixels means
no generated contribution, not permission to relax the checks.

In this mode, after the 3,000-step warm-up, accepted pixels add weak full-frame L1 and
spatial AlexNet LPIPS (0.002 each). Both inputs are neutralized outside
the mask **before** feature extraction and distances are masked too. This
extra backward pass, as in enhanced mode, uses the distortion-field render but can update only
base Gaussian color (DC), not position, pose, opacity, time, motion, higher
SH coefficients, distortion weights or density statistics. Color changes can
still affect subsequent real-view optimization. Raw completed RGB outside
the mask is for inspection only.

**Relation to the [paper](https://arxiv.org/html/2603.26481v1)** (§§3.3–3.4,
4.1.2, 9): 24 views are within its 20–25 range. This path uses the existing
pose/time distortion field, real anchors, pose optimization through step 7,000
and weak generated RGB/perceptual supervision. Unlike the paper's ViewCrafter
and COLMAP setup, this uses VGGT calibration, masked Wan windows, a separate
spatial sweep in enhanced mode, area-based sampling and stricter generation
gates. The adaptive weights are engineering choices, not paper results. It is not a reproduction
of the paper's reported metrics. Compare identical playback poses and times,
especially subject boundaries, motion and flicker, before judging quality.

**The adapter was published for text-to-video, not masked refinement or
camera control.** The four-step schedule starts near pure noise, so unseen
areas can contain invented content. Depth errors, thin objects, reflections and
poor overlap can cause ghosts or incorrect occlusion. Shared frame indices
do not synchronize a misaligned recording or guarantee that independently
generated holes agree across cameras or clips.

### Optional: Python entry point

From a writable Git clone with the host prerequisites already installed,
`python3 run.py 4DGS/pp_02_back_to_mat` writes to `output/pp_02_back_to_mat`; `--output`
sets the **exact** new scene path. Add `--batch` to accept either layout
and treat `--output` as the **parent** of the scene directories instead.
`--check-input` performs only the CPU decode/timing check, with no model downloads.
For recovery, repeat your training command with `--resume`, including the original
`--frames` and output options if used.
Quote video and results paths with spaces.

By default the wrapper processes **all frames**. `--views-per-gap` requires
an explicit virtual mode on new runs. Virtual runs use `8` with four inputs
and `1` otherwise. Explicit positive
overrides take priority; omitting this flag on resume reuses the saved count.
`--frames` selects an exact prefix, not a sampling interval.
More frames also increase training memory and disk use.

### What runs automatically

1. Bootstrap a private Python 3.11 environment and PyAV decoder, validate and
   extract the videos. Install the [core Linux dependencies](preprocess/video-core.in)
   constrained by [the lock](preprocess/video.lock) or the full lock for Wan generation,
   initialize only VGGT at its Git pin, verify local NVIDIA
   compiler/runtime/header archives by SHA-256, and build `simple-knn` and the
   project's JIT rasterizer. Existing installs and downloads are reused.
   `.sparsecam4d/` holds the `wan22-5b-env` environment, toolkit and extension
   cache. Model files live separately in the [shared cache](#download-models-only-optional).
2. Verify or fetch only the required pinned models. Record the
   [5B conversion](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B-Diffusers/tree/b8fff7315c768468a5333511427288870b2e9635)
   and adapter revisions in `capture.json` for the Wan modes. Memory-map VGGT, transfer only the
   model parts needed for pose and depth, and build `vggt.ply` from the first
   synchronized images. Missing or incompatible assets stop the run.
3. Scale VGGT intrinsics from its prediction grid to the fitted images,
   then, for virtual modes, project the full RGB frames at the original capture cadence. For Wan
   inference only, extend the right and bottom edges to multiples of 32
   and repeat the final frame to reach `4k+1` frames. A 1280×720 frame
   gets 16 extra rows, so Wan sees **1280×736**, not a 704-pixel crop.
   Neither spatial nor temporal padding counts as observed. Remove padding
   and restore trusted pixels before saving 1280×720 views.
   The 48-channel VAE compresses space by 16 and time by 4.
   Clips span at most 17 frames and advance by 12, writing each timestamp
   once per camera. Wan loads one checkpoint shard
   at a time onto the GPU. It encodes the prompts once per scene and releases
   UMT5 before loading the transformer. It validates all 300 LoRA pairs and
   fuses them one layer at a time on the GPU without changing the cached files.
   The BF16 transformer and FP32 VAE stay on the GPU across clips and cameras.
   To limit VRAM use at 720p, the decoder keeps attention full-frame and
   runs its final local layers in overlapping strips. It discards the extra
   context at each seam, without downscaling or blending the output.
4. Write `capture.json`, `images/`, and, for virtual runs, `preprocess/time_*/projected/`
   (`guidance/*.npz` for direct texture; `diffusion/` for consensus calibration copies and Wan targets; Wan also
   writes `guidance/` and `appearance/`; enhanced adds `temporal/` and `spatial/`),
   `sfm_transforms_extend.json` and `train.yaml` under the scene directory.
   Run `train.py` with pose optimization and the selected supervision mode.
   The trainer prioritizes the full Gaussian cloud. It adjusts GPU cache
   space as training phases and point counts change, using free VRAM,
   allocator usage, recent peaks and room for new Adam buffers and cloud
   growth. It moves frozen camera Adam state to CPU after step 7,000,
   distortion Adam state and densification statistics at step 15,000.
   Resume maps checkpoints on CPU first; rendering weights
   stay on the GPU. Both color parameter groups share one contiguous
   buffer, avoiding per-view assembly without changing their learning rates.

   The trainer caches RGB and consensus mask
   bytes first to skip decoding and uploads. After warmup, spare VRAM
   can also hold fixed FP32 targets: SSIM means and variances for real
   views and, on legacy Wan resumes only, normalized AlexNet features for generated views. A hit skips
   two SSIM convolutions or one LPIPS target pass. Predictions still use
   normal backpropagation. Caches fill on demand and restart empty on resume.
   Under pressure the trainer evicts loss targets before RGB, then can
   recompute distortion activations in chunks. The CPU image cache stays
   capped at 2.25 GiB. Uploads stage at most one batch (up to 32 MiB of
   image data) ahead and fall back to on-demand copies under pressure.
   These estimates do not guarantee a fit or reduce
   the resolution, number of frames, points or training steps.
   The **600,000 Gaussian budget** limits additions, not density control.
   Real-view gradients and scheduled pruning stay active until step 15,000.
   After pruning, clones and two-child splits compete for open slots by
   average screen-space gradient. Healthy points are not evicted to make
   room. If an older checkpoint exceeds the budget, the next scheduled
   update removes only the lowest-opacity excess after normal pruning.
   The trainer reuses real-view RGB gradients from normal backpropagation.
   It computes grid smoothness once per batch with
   the same weight per generated view and reuses it once the grids freeze.
   Default video training skips depth, alpha and flow outputs and their
   gradients, not depth sorting or RGB blending. Enabling depth, flow, motion
   or lifespan losses keeps the full renderer. Training retains screen-space
   gradients only for densification and computes camera gradients only while
   poses are trainable. Opaque RGB targets skip all-ones mask operations;
   actual alpha masks still weight the losses. Training covers the full scene.
   The log reports steps/s, PyTorch peak allocated and reserved VRAM,
   cache usage, budget and demand, staged uploads and RGB, SSIM and LPIPS hits and misses
   over 50-step windows after warmup and periodically during training.
   VGGT, Wan refinement and training run in separate processes. This workflow skips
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
