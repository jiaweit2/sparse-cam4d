"""Four-bit ArtiFixer inference on independent T4s; no scene or training state."""
from concurrent.futures import ThreadPoolExecutor
import time


def checked_value(x, name):
    import torch
    if not torch.isfinite(x).all():
        raise FloatingPointError(f"Non-finite {name}: {x.device} {x.dtype}")
    return x


def pack_blocks(nets, devices, checkpoint, keep_fp32):
    """Quantize distinct projections concurrently, then replicate only packed weights and scales."""
    import torch
    from .parallel import device_map

    state = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=True)
    for net in nets:
        net.load_state_dict(state, strict=True, assign=True)
    del state
    import bitsandbytes as bnb

    def convert(param, name, key, device):
        dtype = torch.float16 if keep_fp32.isdisjoint((*name.split("."), key)) else torch.float32
        return checked_value(param.detach().to(device=device, dtype=dtype), f"{name}.{key}")

    projections = []
    for name, module in nets[0].named_modules():
        quantize = name.startswith("blocks.") and isinstance(module, torch.nn.Linear)
        if quantize:
            projections.append(name)
        for net, device in zip(nets, devices, strict=True):
            with torch.cuda.device(device):
                layer = net.get_submodule(name)
                for key, param in layer.named_parameters(recurse=False):
                    if not quantize or key != "weight":
                        data = convert(param, name, key, device)
                        setattr(layer, key, torch.nn.Parameter(data, requires_grad=False))
                for key, buf in layer.named_buffers(recurse=False):
                    setattr(layer, key, buf.to(device))

    def pack(device, name):
        weight = nets[0].get_submodule(name).weight
        dense = convert(weight, name, "weight", device).contiguous()
        data, state = bnb.functional.quantize_4bit(dense, blocksize=64, quant_type="nf4", compress_statistics=False)
        return name, data, state

    for name, data, state in device_map(devices, pack, projections):
        for net, device in zip(nets, devices, strict=True):
            with torch.cuda.device(device):
                layer = net.get_submodule(name)
                q = bnb.nn.Linear4bit(layer.in_features, layer.out_features, bias=layer.bias is not None,
                                     device="meta", compute_dtype=torch.float16, quant_type="nf4",
                                     compress_statistics=False)
                # Params4bit.to mutates its QuantState in place. Rehydrate a
                # separate state per device, including the layer's own reference.
                q.weight = bnb.nn.Params4bit.from_prequantized(
                    data, state.as_dict(packed=True), device=device, module=q)
                q.bias = layer.bias
                if (q.weight.dtype != torch.uint8 or q.weight.device != device
                        or q.quant_state is not q.weight.quant_state or q.quant_state.absmax.device != device
                        or q.quant_state.code.device != device or q.quant_state.quant_type != "nf4"
                        or q.quant_state.blocksize != 64 or q.quant_state.nested
                        or 2 * q.weight.numel() != layer.weight.numel()):
                    raise RuntimeError(f"NF4 packing failed at {name} on {device}")
                net.set_submodule(name, q.eval())
    return len(projections)


def load_14b(folder, checkpoint, devices):
    import torch
    from accelerate import init_empty_weights
    from diffusers import AutoencoderKLWan, WanTransformer3DModel
    from model_training.pipeline.wan_kv_cache_pipeline import ArtifixerKvCachePipeline

    config = WanTransformer3DModel.load_config(folder / "transformer", local_files_only=True)
    if (config["num_layers"], config["num_attention_heads"], config["attention_head_dim"]) != (40, 40, 128):
        raise ValueError("Expected the Wan2.1 T2V 14B configuration")
    pipes = []
    for device in devices:
        with torch.cuda.device(device):
            vae, info = AutoencoderKLWan.from_pretrained(
                folder / "vae", local_files_only=True, torch_dtype=torch.float32,
                use_safetensors=True, output_loading_info=True)
            if any(info.values()) or vae.dtype != torch.float32:
                raise RuntimeError(f"Incompatible Wan2.1 VAE: {info}")
            vae.to(device)
            vae.decoder.register_forward_hook(lambda module, args, y: checked_value(y, "unclipped VAE output"))
            with init_empty_weights(include_buffers=False):
                core = WanTransformer3DModel.from_config(config)
                pipe = ArtifixerKvCachePipeline(
                    vae, core, None, None, ar_frames_per_chunk=7, local_attn_size=21, sink_size=7,
                    gradient_checkpointing=False, checkpoint_every_n_blocks=1, expand_timesteps=False,
                    attention_backend="native", flow_shift=5., recompute_neighbor_kv=True)
            pipes.append(pipe.eval().requires_grad_(False))
    count = pack_blocks([p.transformer for p in pipes], devices, checkpoint, set(core._keep_in_fp32_modules))
    if count != 560:
        raise RuntimeError(f"Unexpected number of quantized ArtiFixer projections: {count}")
    torch.cuda.empty_cache()
    return pipes


def encode_sweep(pipe, job):
    import numpy as np
    import torch
    controls, rgb, alpha, refs, _ = job
    _, groups, h, w, channels = controls["camera_rays"].shape
    n = controls["neighbor_w2cs"].shape[1]
    if (groups != 7 or channels != 6 or n not in (1, 2) or controls["neighbor_Ks"].shape[1] != n
            or rgb.shape != (25, h, w, 3) or refs.shape != (n, h, w, 3)
            or rgb.dtype != np.uint8 or refs.dtype != np.uint8 or alpha.shape != (25, h, w)
            or alpha.dtype != np.float32 or not np.isfinite(alpha).all() or alpha.min() < 0 or alpha.max() > 1):
        raise ValueError("Mismatched 25-pose RGB, opacity, camera or reference data")

    def frames(x):
        return torch.from_numpy(x).movedim(-1, 1)[None].float().div(255)

    return pipe.encode_video_frames(frames(rgb)), pipe.encode_neighbors(frames(refs), max_neighbors_per_encode=1)


def denoise_sweep(pipe, job, prompt, encoded, steps):
    import torch
    controls, _, alpha, refs, seed = job

    def cast(module, args, kw):
        if kw["ignore_neighbors"] or kw["neighbor_hidden_states"].shape[2] != len(refs):
            raise RuntimeError("Incorrect reference conditioning")
        for name in ("hidden_states", "encoder_hidden_states", "neighbor_hidden_states", "opacity", "camera_rays"):
            kw[name] = checked_value(kw[name].half(), name)
        steps.append(float(kw["timestep"].flatten()[0]))
        return args, kw

    def fp32(module, args, out):
        return (checked_value(out[0], "denoiser output").float(),)

    with (pipe.transformer.register_forward_pre_hook(cast, with_kwargs=True),
          pipe.transformer.register_forward_hook(fp32)):
        z = pipe.generate_samples_from_batch(
            condition=encoded[0], rendered_opacity=torch.from_numpy(alpha)[None], neighbors_condition=encoded[1],
            encoded_prompt=prompt.to(pipe.vae.device), num_inference_steps=4, use_exit_flag=False,
            noise_seed=seed, **controls)
    if len(steps) != 4:
        raise RuntimeError(f"Expected four distilled steps, got {steps}")
    return checked_value(z, "video latents")


def decode_sweep(pipe, job, z):
    y = checked_value(pipe.decode_latents_to_video(z), "decoded video")
    if y.shape != (1, 25, 3, *job[1].shape[1:3]):
        raise ValueError(f"Unexpected ArtiFixer decode shape: {y.shape}")
    return y[0].movedim(1, -1).clamp(0, 1).mul(255).round().byte().cpu().numpy()


def run_14b(pipes, prompt, jobs):
    """One intact causal chunk per GPU, synchronized only at stage boundaries."""
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel
    if len(pipes) != 2 or len(jobs) not in (1, 2):
        raise ValueError("Expected one or two sweeps on two ArtiFixer replicas")
    start = time.monotonic()
    records = [dict(device=str(p.vae.device), steps=[]) for p in pipes[:len(jobs)]]

    def measure(i, stage, fn):
        device = pipes[i].vae.device
        with torch.cuda.device(device), torch.inference_mode():
            a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            torch.cuda.synchronize(device)
            t0 = time.monotonic() - start
            a.record()
            result = fn(i)
            b.record()
            b.synchronize()
            records[i][stage] = dict(start_s=t0, end_s=time.monotonic() - start, cuda_ms=a.elapsed_time(b))
            return result

    with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
        def parallel(stage, fn):
            return list(pool.map(lambda i: measure(i, stage, fn), range(len(jobs))))

        inputs = parallel("encode", lambda i: encode_sweep(pipes[i], jobs[i]))
        # The PyTorch 2.6 SDPA switch is process-wide. Never race it with the FP32 VAE.
        with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
            latents = parallel("denoise", lambda i: denoise_sweep(pipes[i], jobs[i], prompt, inputs[i],
                                                                  records[i]["steps"]))
        outputs = parallel("decode", lambda i: decode_sweep(pipes[i], jobs[i], latents[i]))
    return outputs, records
