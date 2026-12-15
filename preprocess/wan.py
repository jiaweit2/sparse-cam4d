"""Masked video refinement with Wan2.2 TI2V-5B and the four-step NonAR DMD LoRA."""
from contextlib import contextmanager
import json

from diffusers import AutoencoderKLWan, UniPCMultistepScheduler, WanPipeline
import numpy as np
from safetensors import safe_open
import torch
import torch.nn.functional as F
import yaml

from download_models import LORA_DIR, WAN_DIR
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
    """Validate every native Wan adapter pair before fusing one CPU layer at a time."""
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
        layers = []
        for name, dest in targets.items():
            layer = transformer.get_submodule(dest)
            a, b = (adapter.get_tensor(f"base_model.model.{name}.lora_{side}.weight") for side in ("A", "B"))
            if (not isinstance(layer, torch.nn.Linear) or layer.weight.device.type != "cpu"
                    or a.shape != (64, layer.in_features) or b.shape != (layer.out_features, 64)
                    or a.dtype != torch.float32 or b.dtype != torch.float32
                    or not torch.isfinite(a).all() or not torch.isfinite(b).all()):
                raise ValueError(f"Invalid LoRA tensors or destination: {name} -> {dest}")
            layers.append((layer.weight, a, b))
        for weight, a, b in layers:
            merged = torch.addmm(weight.float(), b, a, alpha=config["lora_alpha"] / config["r"]).to(weight.dtype)
            if not torch.isfinite(merged).all():
                raise ValueError("Non-finite weights after Wan2.2 LoRA fusion")
            weight.copy_(merged)


@contextmanager
def on_device(module, device):
    # The VAE runs both before and after the transformer, unlike text-to-video.
    module.to(device)
    try:
        yield
    finally:
        module.to("cpu")
        torch.cuda.empty_cache()


class WanRefiner:
    @torch.inference_mode()
    def __init__(self, device="cuda"):
        self.device = torch.device(device)
        self.generator = torch.Generator(device=self.device).manual_seed(42)
        self.vae = AutoencoderKLWan.from_pretrained(
            WAN_DIR, subfolder="vae", torch_dtype=torch.float32, local_files_only=True, use_safetensors=True,
        )
        pipe = WanPipeline.from_pretrained(
            WAN_DIR, vae=self.vae, torch_dtype=torch.bfloat16, local_files_only=True, use_safetensors=True,
        )
        self.transformer = pipe.transformer
        self.scheduler = pipe.scheduler
        vae = self.vae.config
        dit = self.transformer.config
        if (not pipe.config.expand_timesteps or pipe.transformer_2 is not None
                or not vae.is_residual or vae.patch_size != 2 or vae.z_dim != 48
                or (vae.scale_factor_temporal, vae.scale_factor_spatial) != (4, 16)
                or (dit.in_channels, dit.out_channels) != (48, 48) or tuple(dit.patch_size) != (1, 2, 2)
                or not isinstance(self.scheduler, UniPCMultistepScheduler)
                or not self.scheduler.config.use_flow_sigmas or self.scheduler.config.prediction_type != "flow_prediction"
                or self.scheduler.config.flow_shift != 5.0):
            raise RuntimeError(f"Incompatible Wan2.2 TI2V-5B configuration in {WAN_DIR}")
        stats = torch.tensor([vae.latents_mean, vae.latents_std], device=self.device, dtype=torch.float32)
        if stats.shape != (2, 48) or not torch.isfinite(stats).all() or (stats[1] <= 0).any():
            raise RuntimeError("Invalid Wan2.2 VAE latent normalization")
        self.mean, self.std = stats.view(2, 1, 48, 1, 1, 1)
        merge_lora(self.transformer)
        with on_device(pipe.text_encoder, self.device):
            self.prompt, _ = pipe.encode_prompt(
                prompt="Continuous real footage from a fixed camera, natural detail and consistent motion.",
                do_classifier_free_guidance=False, max_sequence_length=512, device=self.device,
                dtype=self.transformer.dtype,
            )

    @torch.inference_mode()
    def __call__(self, video, observed):
        frames, height, width = observed.shape
        if (video.shape != (frames, height, width, 3) or video.dtype != np.uint8 or observed.dtype != bool
                or not 5 <= frames <= CLIP_FRAMES or frames % 4 != 1 or height % 32 or width % 32):
            raise ValueError(f"Wan2.2 requires aligned RGB/masks, 4k+1 frames (5-{CLIP_FRAMES}) "
                             "and multiples of 32 pixels")
        pixels = torch.from_numpy(video).to(self.device, torch.float32).permute(3, 0, 1, 2).unsqueeze(0)
        with on_device(self.vae, self.device):
            encoded = self.vae.encode(pixels / 127.5 - 1).latent_dist.mode()
        if encoded.shape != (1, 48, 1 + frames // 4, height // 16, width // 16) or not torch.isfinite(encoded).all():
            raise RuntimeError(f"Invalid Wan2.2 encoded latents: {encoded.shape}")
        clean = (encoded - self.mean) / self.std

        # One timestep per transformer patch. The causal VAE encodes frame zero
        # alone, then groups of four. Fully observed patches stay clean at t=0.
        known = torch.from_numpy(observed).to(self.device, torch.float32)
        known = torch.cat((known[:1].expand(3, -1, -1), known))
        missing = F.avg_pool3d(1 - known[None, None], (4, 16, 16))
        tokens = (F.max_pool3d(missing, (1, 2, 2)) > 0).flatten(1).float()

        # The DMD schedule starts near pure noise. Reinject the aligned projection
        # in proportion to observed coverage, even within partially missing patches.
        self.scheduler.set_timesteps(4, device=self.device)
        timesteps = self.scheduler.timesteps
        noise = torch.randn(clean.shape, device=self.device, generator=self.generator)
        latents = self.scheduler.add_noise(clean, noise, timesteps[:1])
        with on_device(self.transformer, self.device):
            for t in timesteps:
                latents = torch.lerp(clean, latents, missing)
                velocity = self.transformer(
                    hidden_states=latents.to(self.transformer.dtype), timestep=tokens * t,
                    encoder_hidden_states=self.prompt, return_dict=False,
                )[0]
                latents = self.scheduler.step(velocity.float(), t, latents, return_dict=False)[0]
        latents = torch.lerp(clean, latents, missing)
        if not torch.isfinite(latents).all():
            raise RuntimeError("Non-finite Wan2.2 denoising result")
        with on_device(self.vae, self.device):
            decoded = self.vae.decode(latents * self.std + self.mean).sample
        if decoded.shape != pixels.shape or not torch.isfinite(decoded).all():
            raise RuntimeError(f"Invalid Wan2.2 decoded video: {decoded.shape}")
        rgb = decoded[0].permute(1, 2, 3, 0).clamp(-1, 1)
        return ((rgb + 1) * 127.5).round().byte().cpu().numpy()
