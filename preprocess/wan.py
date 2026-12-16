"""Masked video refinement with Wan2.2 TI2V-5B and the four-step NonAR DMD LoRA."""
from contextlib import nullcontext
import gc
import json

from diffusers import AutoencoderKLWan, UniPCMultistepScheduler, WanPipeline, WanTransformer3DModel
from diffusers.models.autoencoders.autoencoder_kl_wan import unpatchify
import numpy as np
from safetensors import safe_open
import torch
import torch.nn.functional as F
from transformers import T5TokenizerFast, UMT5EncoderModel
import yaml

from download_models import LORA_DIR, WAN_DIR
from utils.video_options import gpu_profile
from . import wan_t4
from .runtime import CLIP_FRAMES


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
                raise ValueError(f"Non-finite weights after Wan2.2 LoRA fusion: {dest} "
                                 f"({weight.dtype} on {weight.device})")
            weight.copy_(merged)


def load_component(cls, folder, device, dtype):
    # Meta initialization + explicit placement: never assemble a full CPU model before transfer.
    model, info = cls.from_pretrained(
        WAN_DIR / folder, torch_dtype=dtype, device_map={"": device}, low_cpu_mem_usage=True,
        local_files_only=True, use_safetensors=True, output_loading_info=True,
    )
    if any(info.values()):
        raise RuntimeError(f"Incompatible Wan2.2 {folder} weights: {info}")
    if model.dtype != dtype or any(t.device != device for t in (*model.parameters(), *model.buffers())):
        raise RuntimeError(f"Expected Wan2.2 {folder} on {device} with {dtype} weights")
    return model.eval()


def encode_prompt(device, scheduler, *, enhanced=False, dual_t4=False):
    tokenizer = T5TokenizerFast.from_pretrained(WAN_DIR / "tokenizer", local_files_only=True)
    storage = torch.device("cpu") if dual_t4 else device
    encoder = load_component(UMT5EncoderModel, "text_encoder", storage, torch.bfloat16)
    if dual_t4:
        wan_t4.stage_umt5(encoder, device)
    pipe = WanPipeline(tokenizer=tokenizer, text_encoder=encoder, vae=None, scheduler=scheduler)
    text = "Continuous real footage from a fixed camera, natural detail and consistent motion."
    if enhanced:
        text = [
            "Continuous real footage from a fixed camera. Preserve the subject's motion and timing, "
            "identity, clothing and background. Natural, stable fine detail.",
            "A smooth camera sweep around a scene frozen at a single instant. Only the viewpoint changes. "
            "The subject's pose, expression, clothing and lighting stay fixed. Natural fine detail and parallax.",
        ]
    prompt, _ = pipe.encode_prompt(
        prompt=text,
        do_classifier_free_guidance=False, max_sequence_length=512, device=device,
        dtype=torch.float32 if dual_t4 else torch.bfloat16,
    )
    if dual_t4:
        wan_t4.checked(prompt, "UMT5 embeddings")
        return wan_t4.checked(prompt.half(), "UMT5 embeddings after FP16 conversion")
    return prompt


def decode_video(vae, latents, *, dual_t4=False):
    """Keep Wan's global attention intact; bound only the high-resolution FP32 decoder."""
    # Even for small frames, dual-t4 must check for overflow before native decode clamps infinities.
    if not dual_t4 and latents.shape[-2] * latents.shape[-1] <= 1600:
        return vae.decode(latents).sample

    # Diffusers 0.35.1's built-in tiler omits Wan2.2 unpatchify and first_chunk.
    # Run through attention and the first upsampler at full width, in causal order.
    decoder = vae.decoder
    first, *local = decoder.up_blocks
    if (len(local) != 3 or vae.config.num_res_blocks > 2
            or tuple(vae.config.temperal_downsample) != (False, True, True)):
        raise RuntimeError("Unsupported Wan2.2 residual decoder layout for full-resolution refinement")
    cache_size = vae._cached_conv_counts["decoder"]
    cache = [None] * cache_size
    z = vae.post_quant_conv(latents)
    features = []
    for i in range(z.shape[2]):
        index = [0]
        history = z[:, :, max(0, i - 2):i] if i else None
        x = decoder.conv_in(z[:, :, i:i + 1], history)
        x = decoder.mid_block(x, cache, index)
        features.append(first(x, cache, index, first_chunk=i == 0))
    del cache, x

    # At 1/8 resolution, 12 columns cover the entire remaining receptive field:
    # six 3x3 convolutions per block, two nearest + 3x3 upsamplers and the head.
    # Discard halos rather than blending predictions at strip boundaries.
    width = features[0].shape[-1]
    # Five T4 strips limit the widest activation to 56 columns including halos.
    core, halo = (32 if dual_t4 else 40), 12
    strips = []
    for left in range(0, width, core):
        start = max(0, left - halo)
        stop = min(width, left + core + halo)
        offset = (left - start) * 4
        cache = [None] * cache_size
        tail = None
        frames = []
        for i, feature in enumerate(features):
            index = [0]
            x = feature[..., start:stop]
            for block in local:
                x = block(x, cache, index, first_chunk=i == 0)
            x = decoder.nonlinearity(decoder.norm_out(x))
            decoded = decoder.conv_out(x, tail)
            if i + 1 < len(features):
                tail = x[:, :, -2:].clone()
            frames.append(decoded[..., offset:offset + core * 4])
        strips.append(torch.cat(frames, dim=2))
    decoded = unpatchify(torch.cat(strips, dim=-1), vae.config.patch_size)
    return decoded if dual_t4 else decoded.clamp_(-1, 1)


class WanRefiner:
    def _stage(self, name):
        return wan_t4.stage(name, self.device, self.vae_device) if self.dual_t4 else nullcontext()

    @torch.inference_mode()
    def __init__(self, device="cuda", *, enhanced=False):
        self.dual_t4 = gpu_profile() == "dual-t4"
        self.device = torch.device(device)
        if self.dual_t4:
            self.device, self.vae_device = wan_t4.devices(self.device)
        else:
            if self.device.type == "cuda" and self.device.index is None:
                self.device = torch.device("cuda", torch.cuda.current_device())
            self.vae_device = self.device
        self.generator = torch.Generator(device=self.device).manual_seed(42)
        config = WanPipeline.load_config(WAN_DIR, local_files_only=True)
        self.scheduler = UniPCMultistepScheduler.from_pretrained(WAN_DIR / "scheduler", local_files_only=True)
        if (not config.get("expand_timesteps") or config.get("transformer_2") != [None, None]
                or config.get("scheduler") != ["diffusers", "UniPCMultistepScheduler"]
                or not self.scheduler.config.use_flow_sigmas or self.scheduler.config.prediction_type != "flow_prediction"
                or self.scheduler.config.flow_shift != 5.0):
            raise RuntimeError(f"Incompatible Wan2.2 TI2V-5B configuration in {WAN_DIR}")

        with self._stage("UMT5 prompt encoding"):
            prompts = encode_prompt(self.device, self.scheduler, enhanced=enhanced, dual_t4=self.dual_t4)
        self.prompt = prompts[:1]
        self.spatial_prompt = prompts[1:] if enhanced else None
        # Release UMT5, including any reference cycles, before allocating the resident models.
        gc.collect()
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        with self._stage("transformer loading and LoRA fusion"):
            dtype = torch.float16 if self.dual_t4 else torch.bfloat16
            self.transformer = load_component(WanTransformer3DModel, "transformer", self.device, dtype)
            if self.dual_t4:
                wan_t4.prepare_transformer(self.transformer)
            merge_lora(self.transformer)
        with self._stage("VAE loading"):
            self.vae = load_component(AutoencoderKLWan, "vae", self.vae_device, torch.float32)
        vae = self.vae.config
        dit = self.transformer.config
        if (not vae.is_residual or vae.patch_size != 2 or vae.z_dim != 48
                or (vae.scale_factor_temporal, vae.scale_factor_spatial) != (4, 16)
                or (dit.in_channels, dit.out_channels) != (48, 48) or tuple(dit.patch_size) != (1, 2, 2)
                or prompts.shape != (2 if enhanced else 1, 512, dit.text_dim)):
            raise RuntimeError(f"Incompatible Wan2.2 TI2V-5B configuration in {WAN_DIR}")
        stats = torch.tensor([vae.latents_mean, vae.latents_std], device=self.vae_device, dtype=torch.float32)
        if stats.shape != (2, 48) or not torch.isfinite(stats).all() or (stats[1] <= 0).any():
            raise RuntimeError("Invalid Wan2.2 VAE latent normalization")
        self.mean, self.std = stats.view(2, 1, 48, 1, 1, 1)
        self._largest_clip = 0

    @torch.inference_mode()
    def __call__(self, video, observed, *, hints=None, spatial=False):
        prompt = self.spatial_prompt if spatial else self.prompt
        if prompt is None:
            raise ValueError("Spatial Wan sweeps require WanRefiner(enhanced=True)")
        frames, height, width = observed.shape
        if (video.shape != (frames, height, width, 3) or video.dtype != np.uint8 or observed.dtype != bool
                or not 5 <= frames <= CLIP_FRAMES or frames % 4 != 1 or height % 32 or width % 32):
            raise ValueError(f"Wan2.2 requires aligned RGB/masks, 4k+1 frames (5-{CLIP_FRAMES}) "
                             "and multiples of 32 pixels")
        if hints is not None and (hints.shape != observed.shape or hints.dtype != bool or (hints & observed).any()):
            raise ValueError("Wan guidance must be a disjoint, aligned boolean mask")
        with self._stage("VAE encode"):
            pixels = torch.from_numpy(video).to(self.vae_device, torch.float32).permute(3, 0, 1, 2).unsqueeze(0)
            encoded = self.vae.encode(pixels.div_(127.5).sub_(1)).latent_dist.mode()
            del pixels
            if encoded.shape != (1, 48, 1 + frames // 4, height // 16, width // 16):
                raise RuntimeError(f"Invalid Wan2.2 encoded latents: {encoded.shape}")
            if not torch.isfinite(encoded).all():
                raise RuntimeError(f"Non-finite Wan2.2 encoded latents on {encoded.device}")
            clean = ((encoded - self.mean) / self.std).to(self.device)
            del encoded

        with self._stage("masked denoising"):
            latents = self._denoise(clean, observed, hints, prompt)
        with self._stage("VAE decode"):
            z = latents.to(self.vae_device) * self.std + self.mean
            if self.dual_t4:
                wan_t4.checked(z, "VAE decoder input")
            decoded = decode_video(self.vae, z, dual_t4=self.dual_t4)
            if decoded.shape != (1, 3, frames, height, width):
                raise RuntimeError(f"Invalid Wan2.2 decoded video: {decoded.shape}")
            if not torch.isfinite(decoded).all():
                raise RuntimeError(f"Non-finite Wan2.2 decoded video on {decoded.device}")
            rgb = decoded[0].permute(1, 2, 3, 0).clamp(-1, 1)
            output = ((rgb + 1) * 127.5).round().byte().cpu().numpy()
        if self.dual_t4 and video.size > self._largest_clip:
            self._largest_clip = video.size
            print(f"Wan dual-t4 {frames}x{height}x{width}: {wan_t4.memory(self.device)}; "
                  f"{wan_t4.memory(self.vae_device)}", flush=True)
        return output

    def _denoise(self, clean, observed, hints, prompt):
        # One timestep per transformer patch. The causal VAE encodes frame zero
        # alone, then groups of four. Fully observed patches stay clean at t=0.
        known = torch.from_numpy(observed).to(self.device, torch.float32)
        if hints is not None:
            # A single visible camera can steer a noisy patch but cannot freeze it.
            known.add_(torch.from_numpy(hints).to(self.device), alpha=0.25)
        known = torch.cat((known[:1].expand(3, -1, -1), known))
        missing = F.avg_pool3d(1 - known[None, None], (4, 16, 16))
        del known
        tokens = (F.max_pool3d(missing, (1, 2, 2)) > 0).flatten(1).float()

        # The DMD schedule starts near pure noise. Reinject the aligned projection
        # in proportion to observed coverage, even within partially missing patches.
        self.scheduler.set_timesteps(4, device=self.device)
        timesteps = self.scheduler.timesteps
        noise = torch.randn(clean.shape, device=self.device, generator=self.generator)
        latents = self.scheduler.add_noise(clean, noise, timesteps[:1])
        if self.dual_t4:
            wan_t4.checked(latents, "initial noisy latents")
        for step, t in enumerate(timesteps, 1):
            latents = torch.lerp(clean, latents, missing)
            inputs = latents.to(self.transformer.dtype)
            if self.dual_t4:
                wan_t4.checked(inputs, f"transformer input at step {step}")
            velocity = self.transformer(
                hidden_states=inputs, timestep=tokens * t,
                encoder_hidden_states=prompt, return_dict=False,
            )[0]
            if self.dual_t4:
                wan_t4.checked(velocity, f"transformer velocity at step {step}")
            latents = self.scheduler.step(velocity.float(), t, latents, return_dict=False)[0]
            if self.dual_t4:
                wan_t4.checked(latents, f"UniPC output at step {step}")
        latents = torch.lerp(clean, latents, missing)
        if not torch.isfinite(latents).all():
            raise RuntimeError("Non-finite Wan2.2 denoising result")
        return latents
