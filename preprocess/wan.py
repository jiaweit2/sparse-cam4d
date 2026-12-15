"""Masked video refinement with Wan2.2 TI2V-5B and the four-step NonAR DMD LoRA."""
from contextlib import ExitStack, contextmanager
import gc
import json

from diffusers import AutoencoderKLWan, UniPCMultistepScheduler, WanPipeline, WanTransformer3DModel
import numpy as np
from safetensors import safe_open
import torch
import torch.nn.functional as F
from transformers import T5TokenizerFast, UMT5EncoderModel
import yaml

from download_models import LORA_DIR, WAN_DIR
from .runtime import CLIP_FRAMES, turing_attention


MAX_SCORE_BYTES = 128 * 1024**2
LORA_TARGETS = {
    "self_attn.q": "attn1.to_q", "self_attn.k": "attn1.to_k",
    "self_attn.v": "attn1.to_v", "self_attn.o": "attn1.to_out.0",
    "cross_attn.q": "attn2.to_q", "cross_attn.k": "attn2.to_k",
    "cross_attn.v": "attn2.to_v", "cross_attn.o": "attn2.to_out.0",
    "ffn.0": "ffn.net.0.proj", "ffn.2": "ffn.net.2",
}


@torch.no_grad()
def merge_lora(transformer):
    """Validate all native Wan pairs, then fuse one layer at a time on its device."""
    config = json.loads((LORA_DIR / "adapter_config.json").read_text())
    overrides = yaml.safe_load((LORA_DIR / "inference_overrides.yaml").read_text())
    targets = {f"blocks.{i}.{source}": f"blocks.{i}.{dest}"
               for i in range(30) for source, dest in LORA_TARGETS.items()}
    if (len(transformer.blocks) != 30 or config["base_model_name_or_path"] != "Wan-AI/Wan2.2-TI2V-5B"
            or config["peft_type"] != "LORA" or config["r"] != 64 or config["lora_alpha"] != 64
            or config["bias"] != "none" or config["use_dora"] or config["use_rslora"]
            or config["fan_in_fan_out"] or config["rank_pattern"] or config["alpha_pattern"]
            or sorted(config["target_modules"]) != sorted(targets)):
        raise ValueError(f"Incompatible Wan2.2 5B rank-64 LoRA configuration in {LORA_DIR}")
    if (overrides["algorithm"]["generator_is_causal"] is not False
            or overrides["model_kwargs"]["local_attn_size"] != -1
            or overrides["model_kwargs"]["timestep_shift"] != 5.0
            or overrides["inference"]["sampling_steps"] != 4):
        raise ValueError("Expected full-sequence NonAR DMD, four Flow-UniPC steps with shift 5")

    expected = {f"base_model.model.{name}.lora_{side}.weight" for name in targets for side in ("A", "B")}
    with safe_open(LORA_DIR / "adapter_model.safetensors", framework="pt", device="cpu") as adapter:
        if set(adapter.keys()) != expected:
            raise ValueError("Expected exactly 300 native Wan LoRA A/B pairs")

        def pair(name):
            return (adapter.get_tensor(f"base_model.model.{name}.lora_{side}.weight") for side in ("A", "B"))

        for name, dest in targets.items():
            layer = transformer.get_submodule(dest)
            a, b = pair(name)
            if (not isinstance(layer, torch.nn.Linear) or layer.weight.is_meta
                    or a.shape != (64, layer.in_features) or b.shape != (layer.out_features, 64)
                    or a.dtype != torch.float32 or b.dtype != torch.float32
                    or not torch.isfinite(a).all() or not torch.isfinite(b).all()):
                raise ValueError(f"Invalid LoRA tensors or destination: {name} -> {dest}")
        for name, dest in targets.items():
            weight = transformer.get_submodule(dest).weight
            a, b = (tensor.to(weight.device) for tensor in pair(name))
            merged = torch.addmm(weight.float(), b, a, alpha=config["lora_alpha"] / config["r"]).to(weight.dtype)
            if not torch.isfinite(merged).all():
                raise ValueError("Non-finite weights after Wan2.2 LoRA fusion")
            weight.copy_(merged)


def load_component(cls, folder, device, dtype):
    # Meta initialization + explicit placement avoid a second copy of the checkpoint.
    model, info = cls.from_pretrained(
        WAN_DIR / folder, torch_dtype=dtype, device_map={"": device}, low_cpu_mem_usage=True,
        local_files_only=True, use_safetensors=True, output_loading_info=True,
    )
    if any(info.values()):
        raise RuntimeError(f"Incompatible Wan2.2 {folder} weights: {info}")
    if model.dtype != dtype or any(t.device != device for t in (*model.parameters(), *model.buffers())):
        raise RuntimeError(f"Expected Wan2.2 {folder} on {device} with {dtype} weights")
    return model.eval()


def encode_prompt(device, scheduler):
    tokenizer = T5TokenizerFast.from_pretrained(WAN_DIR / "tokenizer", local_files_only=True)
    # Keep the original BF16 safetensors mapped on CPU. UMT5 can overflow FP16,
    # and materializing the whole encoder in FP32 would require over 21 GiB.
    encoder = load_component(UMT5EncoderModel, "text_encoder", torch.device("cpu"), torch.bfloat16)

    def stage(module, inputs):
        if isinstance(module, torch.nn.Embedding):
            # Gather only the requested rows instead of expanding a 4 GiB vocabulary.
            return (inputs[0].cpu(),)
        module.to(device=device, dtype=torch.float32)

    def release(module, inputs, output):
        module.to("meta")
        if isinstance(module, torch.nn.Embedding):
            return output.to(device=device, dtype=torch.float32)

    for layer in (encoder.shared, *encoder.encoder.block, encoder.encoder.final_layer_norm):
        layer.register_forward_pre_hook(stage)
        layer.register_forward_hook(release)
    pipe = WanPipeline(tokenizer=tokenizer, text_encoder=encoder, vae=None, scheduler=scheduler)
    prompt, _ = pipe.encode_prompt(
        prompt="Continuous real footage from a fixed camera, natural detail and consistent motion.",
        do_classifier_free_guidance=False, max_sequence_length=512, device=device, dtype=torch.float32,
    )
    if not torch.isfinite(prompt).all():
        raise RuntimeError("Non-finite Wan2.2 UMT5 prompt embeddings")
    return prompt


def compact_weights(model, *, fp16_ffn=False):
    skip = None
    linears = []
    if isinstance(model, WanTransformer3DModel):
        # Diffusers excludes these modules and norms from layerwise casting.
        model.patch_embedding.float()
        model.condition_embedder.float()
        model.proj_out.float()
        for module in model.modules():
            if isinstance(module, torch.nn.RMSNorm):
                module.float()
        if fp16_ffn:
            from diffusers.hooks.layerwise_casting import DEFAULT_SKIP_MODULES_PATTERN
            # Only these block linears keep their stored FP16 weights during forward.
            skip = DEFAULT_SKIP_MODULES_PATTERN + (r"^blocks\.\d+\.ffn$",)
            for block in model.blocks:
                block.ffn.half()
                linears.extend((block.ffn.net[0].proj, block.ffn.net[2]))
    model.enable_layerwise_casting(storage_dtype=torch.float16, compute_dtype=torch.float32,
                                  skip_modules_pattern=skip)
    for name, parameter in model.named_parameters():
        if not torch.isfinite(parameter).all():
            raise RuntimeError(f"Non-finite Wan2.2 weights after T4 conversion: {name}")
    return linears


@contextmanager
def _ffn_compute(linears, *, fp16):
    # Keep GELU and residuals in FP32. During replay upcast one projection at
    # a time rather than expanding all 30 blocks' weights on a T4.
    def before(layer, inputs):
        if fp16:
            return (inputs[0].half(),)
        layer.float()

    def after(layer, inputs, output):
        if not fp16:
            layer.half()
        return output.float()

    with ExitStack() as hooks:
        for layer in linears:
            hooks.enter_context(layer.register_forward_pre_hook(before))
            hooks.enter_context(layer.register_forward_hook(after))
        yield


def _wan_attention(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, **kwargs):
    # A 17-frame 720p clip has 4,600 tokens. A dense FP32 score matrix
    # across 24 heads alone would take ~2 GB, before softmax and its temporaries.
    if attn_mask is not None or dropout_p or is_causal:
        raise ValueError("Expected unmasked, non-causal Wan attention without dropout")
    row_bytes = query.size(0) * query.size(1) * key.size(-2) * query.element_size()
    rows = max(1, MAX_SCORE_BYTES // row_bytes)
    if query.size(-2) <= rows:
        return F.scaled_dot_product_attention(query, key, value, **kwargs)
    if query.is_cuda and torch.backends.cuda.can_use_efficient_attention(
            torch.backends.cuda.SDPAParams(query, key, value, None, 0., False, kwargs.get("enable_gqa", False))):
        with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.EFFICIENT_ATTENTION):
            return F.scaled_dot_product_attention(query, key, value, **kwargs)
    # Only split queries. Each softmax still covers every key in the original clip.
    return torch.cat([F.scaled_dot_product_attention(q, key, value, **kwargs)
                      for q in query.split(rows, dim=-2)], dim=-2)


class _BoundWanAttention(torch.overrides.TorchFunctionMode):
    """Limit native SDPA scratch within the pinned Diffusers transformer only."""

    def __torch_function__(self, func, types, args=(), kwargs=None):
        if func is F.scaled_dot_product_attention:
            func = _wan_attention
        return func(*args, **(kwargs or {}))


def vae_tile_size(device, policy):
    if policy == "256" or device.type != "cuda":
        return 256
    free, _ = torch.cuda.mem_get_info(device)
    if free >= 4 * 1024**3:
        return 384
    return 320 if free >= 3 * 1024**3 else 256


def tiled_vae(x, transform, *, decode=False, tile_size=256):
    # Diffusers 0.35.1's built-in tiled path skips Wan2.2 patchify/unpatchify
    # and first_chunk. Run the regular causal VAE on overlapping spatial tiles.
    tile, overlap, blend = (tile_size // 16, 4, 64) if decode else (tile_size, 64, 4)
    stride = tile - overlap

    ramp = torch.linspace(0, 1, blend, device=x.device, dtype=x.dtype)

    def join(parts, axis):
        first = next(parts)
        length = x.size(axis) * 16 if decode else x.size(axis) // 16
        end = first.size(axis)
        if end == length:
            return first
        # Write each stripe once instead of repeatedly concatenating the full video.
        shape = list(first.shape)
        shape[axis] = length
        result = first.new_empty(shape)
        result.narrow(axis, 0, end).copy_(first)
        del first
        for part in parts:
            seam = result.narrow(axis, end - blend, blend)
            seam.lerp_(part.narrow(axis, 0, blend), ramp[:, None] if axis == -2 else ramp)
            count = part.size(axis) - blend
            result.narrow(axis, end, count).copy_(part.narrow(axis, blend, count))
            end += count
        if end != length:
            raise RuntimeError("Incomplete Wan2.2 VAE tile coverage")
        return result

    def row(y):
        return join((transform(x[..., y:y + tile, i:i + tile])
                     for i in range(0, max(1, x.size(-1) - overlap), stride)), -1)

    return join((row(y) for y in range(0, max(1, x.size(-2) - overlap), stride)), -2)


class WanRefiner:
    tile_size = 256
    ffn_linears = ()

    @torch.inference_mode()
    def __init__(self, device="cuda", *, precision="fp32", tile="auto"):
        self.device = torch.device(device)
        if self.device.type == "cuda" and self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        self.generator = torch.Generator(device=self.device).manual_seed(42)
        config = WanPipeline.load_config(WAN_DIR, local_files_only=True)
        self.scheduler = UniPCMultistepScheduler.from_pretrained(WAN_DIR / "scheduler", local_files_only=True)
        if (not config.get("expand_timesteps") or config.get("transformer_2") != [None, None]
                or config.get("scheduler") != ["diffusers", "UniPCMultistepScheduler"]
                or not self.scheduler.config.use_flow_sigmas or self.scheduler.config.prediction_type != "flow_prediction"
                or self.scheduler.config.flow_shift != 5.0):
            raise RuntimeError(f"Incompatible Wan2.2 TI2V-5B configuration in {WAN_DIR}")

        self.prompt = encode_prompt(self.device, self.scheduler)
        # Release UMT5, including any reference cycles, before allocating the resident models.
        gc.collect()
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        self.transformer = load_component(WanTransformer3DModel, "transformer", self.device, torch.float16)
        merge_lora(self.transformer)
        self.ffn_linears = compact_weights(self.transformer, fp16_ffn=precision == "fp16")
        self.vae = load_component(AutoencoderKLWan, "vae", self.device, torch.float32)
        compact_weights(self.vae)
        if self.device.type == "cuda" and tile == "auto":
            # Release conversion scratch once, before measuring resident-model headroom.
            torch.cuda.empty_cache()
        self.tile_size = vae_tile_size(self.device, tile)
        print(f"Wan {self.device}: FFN {precision}, VAE tile {self.tile_size} ({tile})", flush=True)
        vae = self.vae.config
        dit = self.transformer.config
        if (not vae.is_residual or vae.patch_size != 2 or vae.z_dim != 48
                or (vae.scale_factor_temporal, vae.scale_factor_spatial) != (4, 16)
                or (dit.in_channels, dit.out_channels) != (48, 48) or tuple(dit.patch_size) != (1, 2, 2)
                or self.prompt.shape != (1, 512, dit.text_dim)):
            raise RuntimeError(f"Incompatible Wan2.2 TI2V-5B configuration in {WAN_DIR}")
        stats = torch.tensor([vae.latents_mean, vae.latents_std], device=self.device, dtype=torch.float32)
        if stats.shape != (2, 48) or not torch.isfinite(stats).all() or (stats[1] <= 0).any():
            raise RuntimeError("Invalid Wan2.2 VAE latent normalization")
        self.mean, self.std = stats.view(2, 1, 48, 1, 1, 1)

    def _tiled(self, x, transform, *, decode=False):
        try:
            return tiled_vae(x, transform, decode=decode, tile_size=self.tile_size)
        except torch.cuda.OutOfMemoryError:
            if self.tile_size == 256:
                raise
            print(f"Wan {self.device}: VAE tile {self.tile_size} exhausted VRAM; retrying at 256", flush=True)
        # Drop the failed tile's traceback and causal caches before retrying.
        self.tile_size = 256
        self.vae.clear_cache()
        gc.collect()
        torch.cuda.empty_cache()
        return tiled_vae(x, transform, decode=decode, tile_size=256)

    @torch.inference_mode()
    @turing_attention()
    def __call__(self, video, observed):
        frames, height, width = observed.shape
        if (video.shape != (frames, height, width, 3) or video.dtype != np.uint8 or observed.dtype != bool
                or not 5 <= frames <= CLIP_FRAMES or frames % 4 != 1 or height % 32 or width % 32):
            raise ValueError(f"Wan2.2 requires aligned RGB/masks, 4k+1 frames (5-{CLIP_FRAMES}) "
                             "and multiples of 32 pixels")
        pixels = torch.from_numpy(video).to(self.device, torch.float32).permute(3, 0, 1, 2).unsqueeze(0)
        encoded = self._tiled(pixels.div_(127.5).sub_(1), lambda tile: self.vae.encode(tile).latent_dist.mode())
        del pixels
        if encoded.shape != (1, 48, 1 + frames // 4, height // 16, width // 16) or not torch.isfinite(encoded).all():
            raise RuntimeError(f"Invalid Wan2.2 encoded latents: {encoded.shape}")
        clean = (encoded - self.mean) / self.std
        del encoded

        # One timestep per transformer patch. The causal VAE encodes frame zero
        # alone, then groups of four. Fully observed patches stay clean at t=0.
        known = torch.from_numpy(observed).to(self.device, torch.float32)
        known = torch.cat((known[:1].expand(3, -1, -1), known))
        missing = F.avg_pool3d(1 - known[None, None], (4, 16, 16))
        del known
        tokens = (F.max_pool3d(missing, (1, 2, 2)) > 0).flatten(1).float()

        # The DMD schedule starts near pure noise. Reinject the aligned projection
        # in proportion to observed coverage, even within partially missing patches.
        noise = torch.randn(clean.shape, device=self.device, generator=self.generator)
        try:
            with _ffn_compute(self.ffn_linears, fp16=True):
                return self._complete(clean, missing, tokens, noise, video.shape)
        except FloatingPointError as error:
            if not self.ffn_linears:
                raise
            print(f"Wan {self.device}: {error}; replaying this window with FP32 and the same noise", flush=True)
        with _ffn_compute(self.ffn_linears, fp16=False):
            return self._complete(clean, missing, tokens, noise, video.shape)

    def _complete(self, clean, missing, tokens, noise, shape):
        frames, height, width, _ = shape
        self.scheduler.set_timesteps(4, device=self.device)
        timesteps = self.scheduler.timesteps
        latents = self.scheduler.add_noise(clean, noise, timesteps[:1])
        for t in timesteps:
            latents = torch.lerp(clean, latents, missing)
            with _BoundWanAttention():
                velocity = self.transformer(
                    hidden_states=latents, timestep=tokens * t,
                    encoder_hidden_states=self.prompt, return_dict=False,
                )[0]
            if not torch.isfinite(velocity).all():
                raise FloatingPointError(f"Non-finite Wan2.2 transformer velocity at timestep {t.item()}")
            latents = self.scheduler.step(velocity.float(), t, latents, return_dict=False)[0]
        latents = torch.lerp(clean, latents, missing)
        if not torch.isfinite(latents).all():
            raise FloatingPointError("Non-finite Wan2.2 denoising result")
        decoded = self._tiled(latents * self.std + self.mean, lambda tile: self.vae.decode(tile).sample, decode=True)
        if decoded.shape != (1, 3, frames, height, width):
            raise RuntimeError(f"Invalid Wan2.2 decoded video: {decoded.shape}")
        if not torch.isfinite(decoded).all():
            raise FloatingPointError("Non-finite Wan2.2 decoded video")
        rgb = decoded[0].permute(1, 2, 3, 0)
        return rgb.clamp_(-1, 1).add_(1).mul_(127.5).round_().byte().cpu().numpy()
