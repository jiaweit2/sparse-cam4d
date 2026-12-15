"""LightX2V Wan 2.1 I2V rank-64 deltas and four-step sampling for FrameCrafter."""
import torch
from safetensors.torch import load_file


class LightX2VScheduler:
    """ModelTC WanStepDistillScheduler (DMD2) with FrameCrafter's sampler interface."""

    def set_timesteps(self, num_inference_steps, denoising_strength, shift):
        if (num_inference_steps, denoising_strength, shift) != (4, 1.0, 5.0):
            raise ValueError("LightX2V requires four steps, full denoising and shift 5")
        levels = torch.tensor([1000, 750, 500, 250], dtype=torch.float32) / 1000
        self.sigmas = shift * levels / (1 + (shift - 1) * levels)
        self.timesteps = self.sigmas * 1000
        self.index = 0
        self.latents = None

    def step(self, model_output, timestep, sample):
        i = self.index
        if i >= len(self.timesteps) or timestep != self.timesteps[i]:
            raise ValueError("Unexpected LightX2V denoising timestep")
        # Keep the reference FP32 trajectory between BF16 DiT calls.
        flow = model_output.float()
        latents = sample.float() if i == 0 else self.latents
        clean = latents - self.sigmas[i] * flow
        self.index += 1
        if self.index == len(self.timesteps):
            self.latents = None
            return clean.to(sample.dtype)
        self.latents = clean + self.sigmas[self.index] * flow
        return self.latents.to(sample.dtype)


def _adapter_updates(dit, state):
    """Validate every target and tensor before modifying the CPU-resident model."""
    remaining = dict(state)

    def take(key, shape):
        tensor = remaining.pop(key, None)
        if tensor is None or tensor.shape != shape:
            actual = "missing" if tensor is None else tuple(tensor.shape)
            raise ValueError(f"LightX2V {key}: expected {tuple(shape)}, got {actual}")
        return tensor

    updates = []
    for name, param in dit.named_parameters():
        # DiffSynth wraps blocks, norms, the head and image MLP in .module.
        name = name.replace(".module.", ".")
        if name.endswith(".modulation"):
            continue
        layer, kind = name.rsplit(".", 1)
        prefix = f"diffusion_model.{layer}."
        if name == "patch_embedding.weight":
            if param.ndim != 5 or param.shape[1] != 420:
                raise ValueError("Expected FrameCrafter's 420-channel patch embedding")
            # Wan sees 16 latent + 4 mask + 16 VAE channels before the 384 ray channels.
            param = param[:, :36]
        if param.ndim == 2 and name != "head.head.weight":
            up = take(prefix + "lora_up.weight", (param.shape[0], 64))
            down = take(prefix + "lora_down.weight", (64, param.shape[1]))
            updates.append((param, up, down))
        else:
            delta = take(prefix + ("diff_b" if kind == "bias" else "diff"), param.shape)
            updates.append((param, delta, None))
    if remaining:
        raise ValueError(f"Unmatched LightX2V tensor: {min(remaining)}")
    if not any(down is not None for _, _, down in updates):
        raise ValueError("No LightX2V LoRA pairs matched the Wan model")
    return updates


@torch.no_grad()
def enable_lightx2v(pipe, path):
    dit = pipe.dit
    camera_layers = [m for m in dit.modules() if getattr(m, "lora_A_weights", None)]
    if len(camera_layers) != 400 or not all(
        len(m.lora_A_weights) == len(m.lora_B_weights) == 1
        and m.lora_A_weights[0].shape[0] == m.lora_B_weights[0].shape[1] == 32
        for m in camera_layers
    ):
        raise RuntimeError("Expected FrameCrafter's rank-32 camera LoRA on 400 layers before LightX2V")
    updates = _adapter_updates(dit, load_file(path, device="cpu"))
    if any(param.device.type != "cpu" for param, _, _ in updates):
        raise RuntimeError("Load LightX2V before moving FrameCrafter off CPU")

    # Fuse one matrix at a time at strength 1. The hotloader skips dense deltas
    # and unwrapped linears; leave its existing camera LoRA and offload hooks intact.
    for param, delta, down in updates:
        if down is None:
            param.add_(delta)
        else:
            param.copy_(param.float().addmm_(delta.float(), down.float()))
    pipe.scheduler = LightX2VScheduler()
    print(f"Applied LightX2V to {len(updates)} Wan parameters alongside FrameCrafter", flush=True)
