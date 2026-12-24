# SparseCam4D preprocessing

Use the [video launcher](../README.md#train-from-videos) from the repository
root. It trains on **synchronized real cameras only**. There is no pseudo-video
generation, separate depth estimator or color correction of the recordings.

```bash
python3 run.py ~/recordings --check-input
SPARSECAM4D_GPU_PROFILE=dual-t4 python3 run.py ~/recordings --output ~/scene
```

Use a new scene directory, not the recordings directory. Omit the GPU profile
on a supported single GPU. The second command runs the full training schedule;
`--frames` limits the input prefix, not the number of optimizer steps.

## From recordings to training

1. [run.py](../run.py) checks every recording and decodes frames in lockstep.
   It writes `capture.json`, `images/camNN_TTTT.png` and `extracted.sha256`.
2. [views.py](views.py) runs **one joint VGGT prediction** on the first
   synchronized images to obtain a common pose and depth scale. It uses FP32
   on T4. [calibration.py](calibration.py) checks the rig against independent
   static tracks; see `calibration.json` for the selected cameras, decisions
   and errors. Only the separate projection diagnostic requests a photometric fit.
3. Independent camera unprojections can run on both T4s. The ordered cloud is
   sampled once, with up to 120,000 points. `vggt.ply` and
   `preprocess/time_0000/sfm_transforms.json` describe the initialization.
   `projected.sha256` is the recovery boundary for this geometry, not a set of
   virtual training images.
4. The **same preparation process** extends the fixed rig in camera-major
   order, with time `frame_index / frame_count`, then writes
   `sfm_transforms_extend.json`, `train.yaml` and `prepared.sha256`. The
   trainer starts after this process exits. On two T4s the two real renders
   contribute to one optimizer, not two independent scenes.

Only [VGGT](submodules/VGGT) is required as a preprocessing submodule.
[runtime.py](runtime.py) installs [the core dependencies](video-core.in)
constrained by [video.lock](video.lock); `python3 download_models.py` can
prefetch VGGT. `run.py --prefetch-artifixer` optionally overlaps the
standalone repair downloader with full dual-T4 training, never inference.
The optional repair runtime adds [video.in](video.in) and
the 14B loader uses `bitsandbytes==0.47.0`. LPIPS, AlexNet and the
TorchMetrics benchmark metrics are not needed for reconstruction, repair
or native sweep export.

Repeat the training command with `--resume` to verify the saved input,
geometry, prepared data and checkpoints. A valid `projected.sha256` permits
finishing transforms and configuration without VGGT. Virtual, unmarked,
smoke and evaluation captures are **not** converted to real runs. Use the
original checkout for retired workflows. Keep existing checkpoints, model
caches and [third-party notices](NOTICE).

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
