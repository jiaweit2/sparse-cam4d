"""One frozen-time camera sweep through NVIDIA's distilled Wan2.1 ArtiFixer."""
from functools import lru_cache
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import sys
import tarfile
from tempfile import TemporaryDirectory

from accelerate import init_empty_weights
from diffusers import AutoencoderKLWan, WanTransformer3DModel
from diffusers.pipelines.wan.pipeline_wan import prompt_clean
import numpy as np
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from scipy.spatial.transform import Rotation
import torch
from transformers import T5TokenizerFast, UMT5Config, UMT5EncoderModel

from download_models import (
    ARTIFIXER_ASSETS, ARTIFIXER_CHECKPOINT, ARTIFIXER_SOURCE, WAN21_DIR, WAN21_REPO,
    ARTIFIXER_14B_ASSETS, ARTIFIXER_14B_CHECKPOINT, WAN21_14B_DIR, WAN21_14B_REPO, verify,
)
from utils.checkpoints import atomic_output
from . import wan_t4
from .feedback import SIZE, VIEWS


@lru_cache(maxsize=1)
def release(archive):
    """Import only the checkpoint reader and Wan rollout from a verified private copy."""
    verify(ARTIFIXER_SOURCE, archive)
    if "model_training" in sys.modules or "model_eval" in sys.modules:
        raise RuntimeError("Run ArtiFixer in a fresh process without other model_training/model_eval packages")
    with TemporaryDirectory() as tmp, tarfile.open(archive) as source:
        source.extractall(tmp, filter="data")
        root, = Path(tmp).iterdir()
        # The released module imports Torch's newer FA4 registration API even
        # on SM75. Defer just that import to the unused GPU auto-selector.
        config = root / "model_training/net/attention_config.py"
        code = config.read_text()
        optional = "from torch.nn.attention import activate_flash_attention_impl, list_flash_attention_impls\n"
        select = "    impls = list_flash_attention_impls()"
        if code.count(optional) != 1 or code.count(select) != 1:
            raise RuntimeError("Unexpected ArtiFixer attention API")
        config.write_text(code.replace(optional, "").replace(select, "    " + optional + select))
        sys.path.insert(0, str(root))
        try:
            from model_eval.checkpoint_loading import load_model_weights_from_pt
            from model_training.checkpoint_metadata import resolve_camera_pose_alignment
            from model_training.pipeline.wan_kv_cache_pipeline import ArtifixerKvCachePipeline
        finally:
            sys.path.pop(0)
    return ArtifixerKvCachePipeline, load_model_weights_from_pt, resolve_camera_pose_alignment


def conditioning(cameras, baseline_m):
    """Undistorted pinhole equivalent of the release's mean-pose camera conditioning."""
    if len(cameras) != VIEWS or not np.isfinite(baseline_m) or baseline_m <= 0:
        raise ValueError("Expected 25 cameras and a positive measured baseline in meters")
    width, height = cameras[0]["width"], cameras[0]["height"]
    poses = np.array([c["transform_matrix"] for c in cameras], dtype=np.float64)
    lenses = np.array([[c[k] for k in ("fx", "fy", "cx", "cy")] for c in cameras])
    distance = np.linalg.norm(poses[-1, :3, 3] - poses[0, :3, 3])
    if (not np.isfinite(poses).all() or not np.isfinite(lenses).all() or (lenses[:, :2] <= 0).any()
            or distance < 1e-6 or any((c["width"], c["height"]) != (width, height) for c in cameras)):
        raise ValueError("Invalid ArtiFixer camera path or baseline")
    poses = np.linalg.inv(poses[0]) @ poses
    # The release uses metric translations times 0.01, not arbitrary SfM units.
    poses[:, :3, 3] *= .01 * baseline_m / distance
    grouped = np.tile(np.eye(4), (7, 1, 1))
    intrinsics = [lenses[0]]
    for i, start in enumerate(range(1, VIEWS, 4), 1):
        group = poses[start:start + 4]
        grouped[i, :3, :3] = Rotation.from_matrix(group[:, :3, :3]).mean().as_matrix()
        grouped[i, :3, 3] = group[:, :3, 3].mean(0)
        intrinsics.append(lenses[start:start + 4].mean(0))

    def projection(rows):
        k = np.tile(np.eye(3), (len(rows), 1, 1))
        k[:, 0, 0], k[:, 1, 1], k[:, 0, 2], k[:, 1, 2] = (rows / [width, height, width, height]).T
        k[:, :2, 2] -= .5
        return k

    y, x = np.mgrid[:height, :width].astype(np.float32) + .5
    rays = []
    for pose, (fx, fy, cx, cy) in zip(grouped.astype(np.float32), intrinsics, strict=True):
        d = np.stack(((x - cx) / fx, (y - cy) / fy, np.ones_like(x)), axis=2).astype(np.float32)
        d /= np.linalg.norm(d, axis=2, keepdims=True)
        d = d @ pose[:3, :3].T
        # Released checkpoints use moment before direction, unlike the paper.
        rays.append(np.concatenate((np.cross(pose[:3, 3], d), d), axis=2))
    inputs = dict(camera_rays=np.stack(rays), w2cs=np.linalg.inv(grouped), Ks=projection(np.array(intrinsics)),
                  neighbor_w2cs=np.linalg.inv(poses[[0, -1]]), neighbor_Ks=projection(lenses[[0, -1]]))
    return {k: torch.as_tensor(v, dtype=torch.float32).unsqueeze(0) for k, v in inputs.items()}


def _finite(tensor, stage):
    if not torch.isfinite(tensor).all():
        raise FloatingPointError(f"Non-finite ArtiFixer {stage} ({tensor.dtype} on {tensor.device})")
    return tensor


def encode_prompt(folder, caption, device):
    tokenizer = T5TokenizerFast.from_pretrained(folder / "tokenizer", local_files_only=True)
    text = tokenizer(prompt_clean(caption), padding="max_length", max_length=512, return_tensors="pt")
    if not caption.strip() or text.input_ids.shape != (1, 512):
        raise ValueError("Provide a nonempty ArtiFixer scene description of at most 512 tokens")
    folder = folder / "text_encoder"
    with init_empty_weights(include_buffers=False):
        encoder = UMT5EncoderModel(UMT5Config.from_pretrained(folder, local_files_only=True))
    # Wan2.1's FP32 UMT5 export is 22.7 GB. Bind mapped views, not a second
    # full CPU copy, and transfer/release one encoder layer at a time.
    index = json.loads((folder / "model.safetensors.index.json").read_text())["weight_map"]
    state = {}
    for shard in sorted(set(index.values())):
        state.update(load_file(folder / shard))
    state["encoder.embed_tokens.weight"] = state["shared.weight"]
    encoder.load_state_dict(state, strict=True, assign=True)
    del state
    encoder.eval().requires_grad_(False)
    wan_t4.stage_umt5(encoder, device)
    mask = text.attention_mask.to(device)
    output = encoder(text.input_ids.to(device), mask).last_hidden_state
    return _finite(output.masked_fill(~mask.bool().unsqueeze(-1), 0), "text embeddings")


def cached_prompt(folder, caption, device, model, assets):
    """Reuse an exact FP32 encoding only under the verified release and tokenizer contract."""
    identity = dict(format="umt5-fp32-512-v1", caption=caption, model=model, revision=folder.name,
                    assets=[a.sha256 for a in assets],
                    versions={k: version(k) for k in ("diffusers", "transformers", "tokenizers", "ftfy", "torch")})
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    cache = folder / "prompts"
    file = cache / f"{key}.safetensors"
    if cache.is_symlink() or file.is_symlink() or (file.exists() and file.stat().st_nlink != 1):
        raise ValueError(f"Refusing linked prompt cache: {file}")
    dim = UMT5Config.from_pretrained(folder / "text_encoder", local_files_only=True).d_model
    if file.exists():
        with safe_open(file, framework="pt", device="cpu") as saved:
            metadata = saved.metadata()
            value = saved.get_tensor("prompt")
    else:
        value = encode_prompt(folder, caption, device).detach().cpu().contiguous()
        metadata = None
    if value.shape != (1, 512, dim) or value.dtype != torch.float32 or not torch.isfinite(value).all():
        raise ValueError(f"Invalid ArtiFixer prompt embedding: {file}")
    expected = {"identity": key, "sha256": hashlib.sha256(value.numpy()).hexdigest()}
    if metadata is not None:
        if metadata != expected:
            raise ValueError(f"Changed ArtiFixer prompt cache; move it aside and retry: {file}")
    else:
        if file.exists():
            raise ValueError(f"Missing ArtiFixer prompt metadata or concurrent write: {file}")
        cache.mkdir(exist_ok=True)
        with atomic_output(file) as tmp:
            save_file({"prompt": value}, tmp, metadata=expected)
    return value.to(device)


def build_pipeline(vae, config, checkpoint, device, archive):
    pipeline, load_weights, alignment = release(archive)
    alignment(checkpoint, WAN21_REPO, camera_pose_alignment="mean")
    with init_empty_weights(include_buffers=False):
        transformer = WanTransformer3DModel.from_config(config)
        pipe = pipeline(vae=vae, transformer=transformer, tokenizer=None, text_encoder=None,
                        ar_frames_per_chunk=7, local_attn_size=21, sink_size=7, gradient_checkpointing=False,
                        checkpoint_every_n_blocks=1, expand_timesteps=False, flow_shift=5.,
                        attention_backend="_native_efficient" if device.type == "cuda" else None)
    load_weights(pipe.transformer, checkpoint, device=device, dtype=torch.float32)
    pipe.eval().requires_grad_(False)
    pipe.transformer.to(device)
    for name, weight in pipe.transformer.named_parameters():
        if not any(part in name.split(".") for part in transformer._keep_in_fp32_modules):
            weight.data = _finite(weight.half(), name)

    # Upstream owns the scheduler, noise and conditioning on vae.device.
    # Move just the transformer call, keeping matrices and timesteps FP32.
    def place(module, args, kwargs):
        half = {"hidden_states", "encoder_hidden_states", "neighbor_hidden_states", "opacity", "camera_rays"}
        for key, value in kwargs.items():
            if torch.is_tensor(value):
                dtype = torch.float16 if key in half else torch.float32
                kwargs[key] = _finite(value.to(device=device, dtype=dtype), f"transformer input {key}")
        return args, kwargs

    def collect(module, args, output):
        return (_finite(output[0], "denoising step").to(device=vae.device, dtype=torch.float32),)

    pipe.transformer.register_forward_pre_hook(place, with_kwargs=True)
    pipe.transformer.register_forward_hook(collect)
    # AutoencoderKLWan clamps infinities to valid-looking pixels after the causal decoder.
    vae.decoder.register_forward_hook(lambda module, args, output: _finite(output, "VAE decode before clipping"))
    return pipe


class ArtiFixer:
    @torch.no_grad()
    def __init__(self, cameras, baseline_m, caption, *, model="14b"):
        if model not in ("1.3b", "14b"):
            raise ValueError(f"Unknown ArtiFixer model: {model}")
        large = model == "14b"
        self.controls = conditioning(cameras, baseline_m)
        self.devices = wan_t4.devices(torch.device("cuda:0"), tokens=7 * (SIZE[0] // 16) * (SIZE[1] // 16),
                                      heads=40 if large else 12, paired=large)
        primary, secondary = self.devices
        assets = ARTIFIXER_14B_ASSETS if large else ARTIFIXER_ASSETS
        for asset in assets:
            if not asset.path.is_file() or asset.path.is_symlink():
                raise FileNotFoundError(f"Missing or linked {asset.path}; run python3 download_models.py --artifixer {model}")
            verify(asset, asset.path)
        with wan_t4.stage("ArtiFixer UMT5", *self.devices):
            self.prompt = cached_prompt(WAN21_14B_DIR if large else WAN21_DIR, caption, secondary, model, assets)
            torch.cuda.empty_cache()
        self.replicas = None
        with wan_t4.stage("ArtiFixer load", *self.devices):
            if large:
                from .artifixer_14b import load_14b

                _, _, alignment = release(ARTIFIXER_SOURCE.path)
                alignment(ARTIFIXER_14B_CHECKPOINT.path, WAN21_14B_REPO, camera_pose_alignment="mean")
                self.replicas = load_14b(WAN21_14B_DIR, ARTIFIXER_14B_CHECKPOINT.path, self.devices)
                return
            vae, info = AutoencoderKLWan.from_pretrained(
                WAN21_DIR / "vae", torch_dtype=torch.float32, device_map={"": secondary}, local_files_only=True,
                use_safetensors=True, low_cpu_mem_usage=True, output_loading_info=True,
            )
            if (any(info.values()) or vae.dtype != torch.float32
                    or any(t.device != secondary for t in (*vae.parameters(), *vae.buffers()))):
                raise RuntimeError(f"Incompatible Wan2.1 FP32 VAE: {info}")
            config = WanTransformer3DModel.load_config(WAN21_DIR / "transformer", local_files_only=True)
            self.pipe = build_pipeline(vae, config, ARTIFIXER_CHECKPOINT.path, primary, ARTIFIXER_SOURCE.path)

    def batch(self, sweeps):
        if self.replicas is None:
            return [self(*sweep) for sweep in sweeps]
        from .artifixer_14b import run_14b

        with wan_t4.stage("ArtiFixer 14B causal sweeps", *self.devices):
            outputs, timings = run_14b(self.replicas, self.prompt, [(self.controls, *sweep) for sweep in sweeps])
        print(f"ArtiFixer 14B: {timings}; " + "; ".join(map(wan_t4.memory, self.devices)), flush=True)
        return outputs

    @torch.inference_mode()
    def __call__(self, rgb, opacity, references, seed):
        if self.replicas is not None:
            return self.batch([(rgb, opacity, references, seed)])[0]
        _, _, h, w, _ = self.controls["camera_rays"].shape
        if (rgb.shape != (VIEWS, h, w, 3) or references.shape != (2, h, w, 3)
                or rgb.dtype != np.uint8 or references.dtype != np.uint8
                or opacity.shape != (VIEWS, h, w) or opacity.dtype != np.float32 or not np.isfinite(opacity).all()
                or opacity.min() < 0 or opacity.max() > 1):
            raise ValueError("Invalid ArtiFixer RGB, opacity or same-time references")

        def video(frames):
            return torch.from_numpy(frames).permute(0, 3, 1, 2).unsqueeze(0).float() / 255

        with wan_t4.stage("ArtiFixer causal sweep", *self.devices):
            latents = self.pipe.denoise_to_latents(
                rendered_rgb=video(rgb), rendered_opacity=torch.from_numpy(opacity)[None], neighbors=video(references),
                prompt=self.prompt, num_inference_steps=4, max_neighbors_per_encode=1, noise_seed=seed, **self.controls,
            )
            decoded = self.pipe.decode_latents_to_video(_finite(latents, "latents"))
            if decoded.shape != (1, VIEWS, 3, h, w):
                raise ValueError(f"Unexpected ArtiFixer decode shape: {decoded.shape}")
            result = _finite(decoded[0], "decode").permute(0, 2, 3, 1)
            if self.devices[0].type == "cuda":
                print("ArtiFixer sweep: " + "; ".join(map(wan_t4.memory, self.devices)), flush=True)
            return result.clamp(0, 1).mul(255).round().byte().cpu().numpy()
