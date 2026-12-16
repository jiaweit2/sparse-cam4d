"""Placement and precision for one Wan refiner on two independent T4s."""
from contextlib import contextmanager

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from .runtime import check_t4, check_t4_pair


GIB = 1024**3


def memory(device):
    free, total = torch.cuda.mem_get_info(device)
    peak = torch.cuda.max_memory_allocated(device)
    return f"{device}: {free / GIB:.2f}/{total / GIB:.2f} GiB free, {peak / GIB:.2f} GiB peak allocated"


def devices(primary):
    check_t4_pair()
    if primary.type != "cuda" or primary.index not in (None, 0, 1):
        raise RuntimeError("Wan dual-t4 requires cuda:0 or cuda:1 as the primary device")
    if primary.index is None:
        primary = torch.device("cuda:0")
    vae = torch.device("cuda", 1 - primary.index)
    check_t4(primary, "Wan dual-t4 FP16 transformer")
    check_t4(vae, "Wan dual-t4 FP32 VAE")

    # Probe the full 17x736x1280 clip (5x23x40 tokens) before loading any checkpoints.
    with stage("SDPA preflight", primary, vae), sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
        q = torch.zeros(1, 4600, 24, 128, dtype=torch.float16, device=primary).transpose(1, 2)
        try:
            result = torch.nn.functional.scaled_dot_product_attention(q, q, q)
        except torch.cuda.OutOfMemoryError:
            raise
        except RuntimeError as error:
            raise RuntimeError(f"Wan dual-t4 requires PyTorch memory-efficient FP16 SDPA "
                               f"on {primary}: {error}") from error
        checked(result, "memory-efficient SDPA preflight")
    return primary, vae


@contextmanager
def stage(name, primary, vae):
    try:
        yield
    except torch.cuda.OutOfMemoryError as error:
        raise RuntimeError(f"Wan dual-t4 ran out of memory during {name}. Free other GPU workloads. "
                           f"{memory(primary)}; {memory(vae)}. {error}") from error


def stage_umt5(encoder, device):
    """Consume the mapped BF16 checkpoint once, without a full 21 GiB FP32 copy."""
    def load(layer, inputs):
        if isinstance(layer, torch.nn.Embedding):
            # Gather only the requested rows of the 256k vocabulary on CPU.
            return (inputs[0].cpu(),)
        layer.to(device=device, dtype=torch.float32)

    def release(layer, inputs, output):
        layer.to("meta")
        if isinstance(layer, torch.nn.Embedding):
            return output.to(device=device, dtype=torch.float32)

    for layer in (encoder.shared, *encoder.encoder.block, encoder.encoder.final_layer_norm):
        layer.register_forward_pre_hook(load)
        layer.register_forward_hook(release)


def checked(tensor, stage):
    if not torch.isfinite(tensor).all():
        raise FloatingPointError(f"Non-finite Wan2.2 {stage} ({tensor.dtype} on {tensor.device})")
    return tensor


def prepare_transformer(transformer):
    # Diffusers keeps sensitive layers (including time_embedder) in FP32.
    for name, weight in transformer.named_parameters():
        checked(weight, f"transformer weight after conversion: {name}")
    # 4,600 tokens x 24 heads: do not permit dense math or FlashAttention fallback.
    transformer.set_attention_backend("_native_efficient")
