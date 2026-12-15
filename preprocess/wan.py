"""Masked video-to-video refinement with the pinned Wan2.2 TI2V-5B components."""
from contextlib import contextmanager

from diffusers import AutoencoderKLWan, UniPCMultistepScheduler, WanPipeline
import numpy as np
import torch
import torch.nn.functional as F

from .runtime import CLIP_FRAMES, WAN_DIR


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
        editable = F.avg_pool3d(known[None, None], (4, 32, 32)) < 1
        mask = editable.repeat_interleave(2, -2).repeat_interleave(2, -1)
        tokens = editable.flatten(1).float()

        # Use only the low-noise tail (~0.56 initial flow sigma), never a
        # random video or a single image as the source for later timestamps.
        self.scheduler.set_timesteps(50, device=self.device)
        self.scheduler.set_begin_index(40)
        timesteps = self.scheduler.timesteps[self.scheduler.begin_index:]
        noise = torch.randn(clean.shape, device=self.device, generator=self.generator)
        latents = self.scheduler.add_noise(clean, noise, timesteps[:1])
        with on_device(self.transformer, self.device):
            for t in timesteps:
                latents = torch.where(mask, latents, clean)
                velocity = self.transformer(
                    hidden_states=latents.to(self.transformer.dtype), timestep=tokens * t,
                    encoder_hidden_states=self.prompt, return_dict=False,
                )[0]
                latents = self.scheduler.step(velocity.float(), t, latents, return_dict=False)[0]
        latents = torch.where(mask, latents, clean)
        if not torch.isfinite(latents).all():
            raise RuntimeError("Non-finite Wan2.2 denoising result")
        with on_device(self.vae, self.device):
            decoded = self.vae.decode(latents * self.std + self.mean).sample
        if decoded.shape != pixels.shape or not torch.isfinite(decoded).all():
            raise RuntimeError(f"Invalid Wan2.2 decoded video: {decoded.shape}")
        rgb = decoded[0].permute(1, 2, 3, 0).clamp(-1, 1)
        return ((rgb + 1) * 127.5).round().byte().cpu().numpy()
