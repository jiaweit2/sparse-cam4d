"""Frozen-time camera sweeps through NVIDIA's distilled Wan2.1 14B ArtiFixer."""
from functools import lru_cache
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import sys
import tarfile
from tempfile import TemporaryDirectory

from accelerate import init_empty_weights
from diffusers.pipelines.wan.pipeline_wan import prompt_clean
import numpy as np
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from scipy.spatial.transform import Rotation
import torch
from transformers import T5TokenizerFast, UMT5Config, UMT5EncoderModel

from download_models import (
    ARTIFIXER_14B_ASSETS, ARTIFIXER_14B_CHECKPOINT, ARTIFIXER_MODEL, ARTIFIXER_SOURCE,
    ARTIFIXER_TEXT_ASSETS, WAN21_14B_DIR, WAN21_14B_REPO, nf4_cache, prompt_cache, verify,
)
from utils.checkpoints import atomic_output
from . import artifixer_14b, wan_t4
from .feedback import SIZE, VIEWS


@lru_cache(maxsize=1)
def release(archive):
    """Import the Wan rollout and alignment check from a verified private copy."""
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
            from model_training.checkpoint_metadata import resolve_camera_pose_alignment
            from model_training.pipeline.wan_kv_cache_pipeline import ArtifixerKvCachePipeline
        finally:
            sys.path.pop(0)
    return ArtifixerKvCachePipeline, resolve_camera_pose_alignment


def conditioning(cameras, baseline_m):
    """Undistorted pinhole equivalent of the release's mean-pose camera conditioning."""
    if len(cameras) != VIEWS or not np.isfinite(baseline_m) or baseline_m <= 0:
        raise ValueError("Expected 25 cameras and a positive baseline in meters")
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


def _verify_asset(asset):
    if not asset.path.is_file() or asset.path.is_symlink():
        raise FileNotFoundError(f"Missing or linked {asset.path}; run python3 download_models.py --artifixer 14b")
    verify(asset, asset.path)


def cached_prompt(folder, caption, device, assets, *, check=_verify_asset):
    """Reuse an exact FP32 encoding only under the verified release and tokenizer contract."""
    identity = dict(format="umt5-fp32-512-v1", caption=caption, model=ARTIFIXER_MODEL, revision=folder.name,
                    assets=[a.sha256 for a in assets],
                    versions={k: version(k) for k in ("diffusers", "transformers", "tokenizers", "ftfy", "torch")})
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    external = prompt_cache()
    cache = external or folder / "prompts"
    file = cache / f"{key}.safetensors"
    if cache.is_symlink() or file.is_symlink() or (file.exists() and file.stat().st_nlink != 1):
        raise ValueError(f"Refusing linked prompt cache: {file}")
    dim = UMT5Config.from_pretrained(folder / "text_encoder", local_files_only=True).d_model
    if file.exists():
        with safe_open(file, framework="pt", device="cpu") as saved:
            metadata = saved.metadata()
            value = saved.get_tensor("prompt")
    else:
        if external is not None:
            raise FileNotFoundError(f"No matching verified prompt in {external}; "
                                    "unset SPARSECAM4D_PROMPT_CACHE and prefetch the text encoder")
        for asset in assets:
            if asset in ARTIFIXER_TEXT_ASSETS:
                check(asset)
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
    return value


class ArtiFixer:
    @torch.no_grad()
    def __init__(self, cameras, baseline_m, caption, *, model=ARTIFIXER_MODEL, other_captions=()):
        if model != ARTIFIXER_MODEL:
            raise ValueError(f"Unsupported ArtiFixer model {model!r}; only {ARTIFIXER_MODEL} is available")
        self.controls = conditioning(cameras, baseline_m)
        cache, digest = nf4_cache()
        self.devices = wan_t4.devices(torch.device("cuda:0"), tokens=7 * (SIZE[0] // 16) * (SIZE[1] // 16))
        check = lru_cache(maxsize=None)(_verify_asset)
        for asset in ARTIFIXER_14B_ASSETS:
            if asset in ARTIFIXER_TEXT_ASSETS or (digest is not None and asset == ARTIFIXER_14B_CHECKPOINT):
                continue
            check(asset)
        # Prepare all unique prompts on CPU before the two Wan replicas take the cards.
        with wan_t4.stage("ArtiFixer UMT5", *self.devices):
            self.prompts = {text: cached_prompt(WAN21_14B_DIR, text, self.devices[1], ARTIFIXER_14B_ASSETS, check=check)
                            for text in dict.fromkeys((caption, *other_captions))}
            self.prompt = self.prompts[caption].to(self.devices[1])
            torch.cuda.empty_cache()
        with wan_t4.stage("ArtiFixer load", *self.devices):
            _, alignment = release(ARTIFIXER_SOURCE.path)
            if digest is None:
                alignment(ARTIFIXER_14B_CHECKPOINT.path, WAN21_14B_REPO, camera_pose_alignment="mean")
            self.replicas = artifixer_14b.load_14b(WAN21_14B_DIR, ARTIFIXER_14B_CHECKPOINT.path, self.devices,
                                                  cache=cache, manifest_sha256=digest)

    def set_scene(self, cameras, baseline_m, caption):
        if caption not in self.prompts:
            raise ValueError("Prepare each scene caption before loading the ArtiFixer replicas")
        self.controls = conditioning(cameras, baseline_m)
        self.prompt = self.prompts[caption].to(self.devices[1])

    def batch(self, sweeps):
        with wan_t4.stage("ArtiFixer 14B causal sweeps", *self.devices):
            jobs = [(self.controls, *sweep) for sweep in sweeps]
            outputs, timings = artifixer_14b.run_14b(self.replicas, self.prompt, jobs)
        print(f"ArtiFixer 14B: {timings}; " + "; ".join(map(wan_t4.memory, self.devices)), flush=True)
        return outputs

    def __call__(self, rgb, opacity, references, seed):
        return self.batch([(rgb, opacity, references, seed)])[0]
