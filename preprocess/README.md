# SparseCam4D preprocessing

Use the [video launcher](../README.md#train-from-videos) from the repository
root. A new `dual-t4` scene uses **ArtiFixer before the only 4DGS training
run**. Review the [noncommercial model terms](../README.md#artifixer-feedback)
before starting. No 4DGS checkpoint is needed for generation.

```bash
python3 run.py ~/recordings --check-input
SPARSECAM4D_GPU_PROFILE=dual-t4 python3 run.py ~/recordings --output ~/scene
```

Use a new scene directory, not the recordings directory. Omit the GPU profile
on a supported single GPU, or set `SPARSECAM4D_VIRTUAL_SUPERVISION=real`
on dual T4s for real-only training. `--frames` limits the input prefix, not
the number of optimizer steps.

## From recordings to training

1. [run.py](../run.py) checks every recording and decodes frames in lockstep.
   It writes `capture.json`, `images/camNN_TTTT.png` and `extracted.sha256`.
2. [views.py](views.py) runs **one joint VGGT prediction** on the first
   synchronized images to obtain a common pose and depth scale. It uses FP32
   on T4. [calibration.py](calibration.py) checks the rig against independent
   static tracks; see `calibration.json` for the selected cameras, decisions
   and errors. Only the separate projection diagnostic requests a photometric fit.
3. Up to 120,000 points from the real cameras initialize `vggt.ply`.
   `preprocess/time_0000/sfm_transforms.json` contains only the real rig.
   Real-only runs write `projected.sha256` here and skip to step 6.
4. [novel_views.py](novel_views.py) aligns each synchronized VGGT prediction
   to that rig using adjacent baselines. It rejects isolated depth spikes
   in stable regions and stores cropped RGB, camera Z and trusted masks in
   `preprocess/depth-TTTT.npz`. After releasing VGGT, it compares middle-frame
   Z with MoGe-2 on the same crop, or uses `--baseline-m` for cameras 0 and 1.
   `preprocess/controls.json` records the calibrated path, scale evidence
   and distances for all adjacent pairs. Only ArtiFixer conditioning uses
   meters. `projected.sha256` covers these files and the real inputs.
5. A separate process runs one pair of **Wan2.1 14B NF4** replicas across
   the batch. Each job uses both endpoint photos from one instant and
   25 poses with projected RGB, opacity and camera controls. An optional
   `--caption` replaces the neutral description. The midpoint prediction
   at pose index 12 becomes `generated/camNN_TTTT.png`; alpha is binary
   support, **not** transparency. The matching `.npy` stores real-derived
   camera Z in scene units, zero outside support. `generated/support.json`
   lists accepted pixels per camera and frame. `generated.sha256` binds
   these outputs and per-target receipts to the projection inputs.
6. [views.py](views.py) writes `sfm_transforms_extend.json`, `train.yaml`
   and `prepared.sha256`. Each camera keeps one ID across time; generated
   IDs start after the last real camera. All records use the same
   `frame_index / frame_count` clock. The original photos stay intact.
   The launcher starts [train.py](../train.py) only after preprocessing
   and diffusion have exited.

### What counts as a training target

A single visible source can condition ArtiFixer but cannot supervise 4DGS.
At the midpoint, two depth-tested bilinear footprints must agree on the
visible surface (2% depth tolerance) and color (24 levels per channel).
The prediction must agree with their mean at that pixel and over the
supported part of a 5×5 patch. Reject endpoint copies and predictions
matching less than half of the **corroborated pixels**, not half the image.
Empty masks are not sampled. A completely unsupported gap stops the run
instead of silently falling back to real-only training. Sparse agreement
does not establish accuracy on the moving subject or unseen surfaces.

Each mixed epoch pairs every real photo on GPU 0 with one same-time view
on GPU 1. All supported midpoints occur once, even for one-pixel masks;
other partners are real. Real photos retain RGB/SSIM and density control.
The [masked objective](../utils/loss_utils.py) uses generated RGB (0.10)
and opacity-weighted relative Z error (0.02), with a normalization floor
of 1% of the image area. Only position and base color receive these gradients.
Poses are fixed. Both cards feed one optimizer on GPU 0. Check the
`ArtiFixer peer contributions` log and `sparsecam4d.artifixer` checkpoint
state for virtual steps, nonzero color and position gradients and nonzero
depth losses. Missing color or position contributions block publication.

Only [VGGT](submodules/VGGT) is required as a preprocessing submodule.
[runtime.py](runtime.py) installs [the core dependencies](video-core.in)
constrained by [video.lock](video.lock); `python3 download_models.py` can
prefetch VGGT. Generation and optional repair use [video.in](video.in)
and `bitsandbytes==0.47.0`. Mixed runs fetch missing assets automatically;
see [private NF4 and prompt reuse](../README.md#reuse-wan-across-clips-and-sessions).
`--prefetch-artifixer` is only useful for later repair of real-only runs.
LPIPS, AlexNet and the TorchMetrics benchmark metrics are not needed for
reconstruction, repair or native sweep export.

Repeat the training command with `--resume` to verify the saved input,
geometry, generated targets, prepared data and checkpoints. A verified
projection skips VGGT and scale estimation. Interrupted inference skips
checksummed midpoint RGB/depth pairs; a verified generated stage skips Wan.
Prepared scenes go straight to training. Existing verified real scenes
keep their original mode and receipts. Use a fresh output to change modes,
caption or baseline. Use the original checkout for retired workflows.
Keep existing checkpoints, model caches and [third-party notices](NOTICE).

## Optional post-training repair

Follow the [ArtiFixer commands and license terms](../README.md#artifixer-feedback)
on a finished dual-T4 `real` scene. This step never supplies training inputs
to `run.py` or repeats the full optimization.

- [scripts/artifixer.py](../scripts/artifixer.py) restores fitted poses,
  renders native RGB, opacity and depth across two devices and checks
  overlapping three-instant windows for necessary real support. It stages
  only needed full sweeps on disk and releases native GPU scenes before
  loading diffusion. A neighboring instant can be context without being
  eligible for an update itself. With [`--next`](../README.md#reuse-wan-across-clips-and-sessions)
  it stages each distinct scene before sharing the replicas, then releases
  them before verifying each round against its own inputs.
- Without `--baseline-m`, [metric_scale.py](metric_scale.py) renders the
  **original training checkpoint** at the fitted cameras at `frames // 2`.
  It compares opacity-normalized camera Z with [MoGe-2](../README.md#artifixer-feedback)
  metric Z on the same uncropped RGB grid. Independent cameras run on both
  T4s, in separate native and FP32 MoGe phases, before loading Wan. No
  estimated depth maps are saved or used for supervision.
- Only masked, opaque, locally smooth and photo-consistent pixels count.
  Each camera needs at least 512 inliers and 1% of the image, spread over
  at least four cells of a 4×4 grid (32 inliers per cell), with more than
  2% depth variation between the 10th and 90th percentiles. At least 60%
  of valid ratios must lie within 20% of that camera's median. The largest
  camera median may exceed the smallest by at most 25%. The median across
  cameras gives a single scale. The checksummed `artifixer/camera-scale.json`
  and the round request bind that estimate to the real scene, checkpoint,
  sample and model pins. A measured override uses neither MoGe nor this cache.
- [artifixer.py](artifixer.py) uses same-time real endpoint photographs,
  calibrated rays, the estimated or measured baseline and a caption. Only
  its conditioning translations use metric distance times 0.01, matching
  NVIDIA's convention. The [14B loader](artifixer_14b.py)
  packs each projection once, replicates packed NF4 weights with separate
  per-device state and reuses the models across pairs of instants. Each
  inference still sees all 25 poses. Checksummed resume files keep both
  native endpoints, the seven tested poses, their predictions and both
  photographs (18,579,456 raw bytes per instant at 512×288).
- The portable [NF4 cache helper](artifixer_nf4.py) needs Python 3.11,
  PyTorch, safetensors and bitsandbytes, not repository imports.
  `save_packed(directory, net, identity)` takes one already verified,
  packed transformer and returns the manifest digest to keep separately.
  `load_packed(directory, nets, devices, keep_fp32, identity, manifest_sha256)`
  fills two fresh meta transformers, one shard at a time. Use the set of
  Wan core FP32 module names and `download_models.ARTIFIXER_NF4_IDENTITY`
  for the pinned release. The manifest binds source, checkpoint and Wan
  revisions, original weight and config hashes, quantization and runtime.
  Every shard is hashed before decoding, including non-quantized parameters
  and rotary buffers. The original 14B request and prompt identities do not change.
- [feedback.py](feedback.py) checks real reprojections, neighboring poses
  and stationary or tracked temporal support. After releasing diffusion,
  the native renderer fits bounded base color or verifies time-local surface
  additions. Both use all real cameras, not just the two generator references.
  A rejected round publishes no accepted checkpoint. A successful round
  saves `scene.pth` and `result.json` separately from the training model.
  `--render-to` needs neither diffusion nor its weights.

For a short **reconstruction** control use the [PP02 real-only baseline](../README.md#pp02-real-only-reconstruction-baseline).
The [PP02 projection diagnostic](../README.md#pp02-camera-03-holdout-no-training)
only counts support. It cannot establish held-out render quality or justify
a repair. The original benchmark uses [already prepared data](../README.md#original-benchmark-workflow);
the old ViewCrafter preprocessing stack is no longer provided.
