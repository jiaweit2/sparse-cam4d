"""Portable, private ArtiFixer 14B transformer cache. No project or model-download dependencies."""
import hashlib
from itertools import chain
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory


BNB_VERSION = "0.47.0"
PROJECTIONS = 560
_STATS = ("absmax", "quant_map", "quant_state.bitsandbytes__nf4")


def _contract(identity):
    import bitsandbytes as bnb
    import safetensors
    import torch

    pins = dict(source=40, checkpoint=40, wan21=40, weights_sha256=64, config_sha256=64)
    if set(identity) != set(pins) or any(not re.fullmatch(f"[0-9a-f]{{{n}}}", identity[k]) for k, n in pins.items()):
        raise ValueError("Expected pinned ArtiFixer source, checkpoint, Wan revision and file hashes")
    if bnb.__version__ != BNB_VERSION:
        raise ValueError(f"ArtiFixer NF4 requires bitsandbytes=={BNB_VERSION}")
    return dict(format="artifixer-14b-nf4-v1", identity=identity, projections=PROJECTIONS,
                torch=str(torch.__version__), safetensors=safetensors.__version__, bitsandbytes=BNB_VERSION,
                quantization=dict(type="nf4", blocksize=64, double_quant=False, compute="float16"))


def _layout(net):
    # Include non-persistent buffers (e.g. rotary frequencies), not just state_dict entries.
    shards = {}
    for key, tensor in chain(net.named_parameters(), net.named_buffers()):
        name = f"block-{int(key.split('.')[1]):02d}" if key.startswith("blocks.") else "core"
        shards.setdefault(name + ".safetensors", {})[key] = tensor
    return shards


def _projection(name, layer, key):
    import torch

    return key == "weight" and name.startswith("blocks.") and isinstance(layer, torch.nn.Linear)


def _check_projection(name, layer, device):
    import torch

    w = layer.weight
    state = getattr(w, "quant_state", None)
    n = layer.in_features * layer.out_features
    if (state is None or layer.quant_state is not state or w.dtype != torch.uint8 or w.device != device
            or w.shape != (n // 2, 1) or state.shape != (layer.out_features, layer.in_features)
            or state.quant_type != "nf4" or state.blocksize != 64 or state.nested
            or state.absmax.device != device or state.absmax.dtype != torch.float32
            or state.absmax.shape != ((n + 63) // 64,) or state.code.device != device
            or state.code.dtype != torch.float32 or state.code.shape != (16,)):
        raise ValueError(f"Invalid NF4 projection {name} on {device}")


def bind_projection(name, layer, device, data, stats):
    """Bind a fresh QuantState per replica; Params4bit.to would mutate shared state."""
    import bitsandbytes as bnb
    import torch

    q = bnb.nn.Linear4bit(layer.in_features, layer.out_features, bias=layer.bias is not None,
                         device="meta", compute_dtype=torch.float16, quant_type="nf4", compress_statistics=False)
    q.weight = bnb.nn.Params4bit.from_prequantized(data, stats, device=device, module=q)
    q.bias = layer.bias
    _check_projection(name, q, device)
    return q.eval()


def _write_shard(path, net, fields):
    from safetensors.torch import save_file

    tensors = {}
    count = 0
    for key, tensor in fields.items():
        name, _, attr = key.rpartition(".")
        layer = net.get_submodule(name)
        tensors[key] = tensor.detach()
        if _projection(name, layer, attr):
            _check_projection(name, layer, tensor.device)
            stats = layer.quant_state.as_dict(packed=True)
            if set(stats) != set(_STATS):
                raise ValueError(f"Unexpected NF4 state for {name}")
            tensors.update({f"{key}.{k}": v for k, v in stats.items()})
            count += 1
    save_file({k: v.to("cpu", copy=True).contiguous() for k, v in tensors.items()}, path)
    return count


def save_packed(directory, net, identity):
    """Publish one verified, already-packed transformer; keep the returned digest separately."""
    root = Path(directory)
    if root.is_symlink() or root.exists():
        raise FileExistsError(f"Use a new directory for the private ArtiFixer NF4 export: {root}")
    manifest = _contract(identity)
    root.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".nf4-", dir=root.parent) as tmp:
        folder = Path(tmp) / "packed"
        folder.mkdir(mode=0o700)
        shards = {}
        count = 0
        for name, fields in _layout(net).items():
            path = folder / name
            count += _write_shard(path, net, fields)
            with path.open("rb") as stream:
                shards[name] = dict(size=path.stat().st_size, sha256=hashlib.file_digest(stream, "sha256").hexdigest())
        if count != PROJECTIONS:
            raise ValueError(f"Expected {PROJECTIONS} ArtiFixer NF4 projections, got {count}")
        raw = (json.dumps(dict(manifest, shards=shards), sort_keys=True, indent=2) + "\n").encode()
        (folder / "manifest.json").write_bytes(raw)
        folder.rename(root)
    return hashlib.sha256(raw).hexdigest()


def _file(path):
    if path.is_symlink() or not path.is_file() or path.stat().st_nlink != 1:
        raise ValueError(f"Missing or linked ArtiFixer NF4 cache file: {path}")
    return path.stat().st_size


def _restore_shard(net, device, keep_fp32, fields, tensors):
    import torch

    count = 0
    for key, target in fields.items():
        name, _, attr = key.rpartition(".")
        layer = net.get_submodule(name)
        parameter = isinstance(target, torch.nn.Parameter)
        dtype = target.dtype
        if parameter:
            dtype = torch.float16 if keep_fp32.isdisjoint(key.split(".")) else torch.float32
        value = tensors.pop(key)
        if _projection(name, layer, attr):
            stats = {k: tensors.pop(f"{key}.{k}") for k in _STATS}
            if (not torch.isfinite(stats["absmax"]).all() or (stats["absmax"] < 0).any()
                    or not torch.isfinite(stats["quant_map"]).all()):
                raise ValueError(f"Invalid cached NF4 scales or codebook for {key}")
            for k in ("absmax", "quant_map"):
                stats[k] = stats[k].to(device, copy=True)
            q = bind_projection(name, layer, device, value.to(device, copy=True), stats)
            if q.quant_state.dtype != dtype:
                raise ValueError(f"Wrong NF4 precision for {key}")
            net.set_submodule(name, q)
            count += 1
        else:
            if value.shape != target.shape or value.dtype != dtype or not torch.isfinite(value).all():
                raise ValueError(f"Invalid cached ArtiFixer tensor: {key}")
            value = value.to(device, copy=True)
            setattr(layer, attr, torch.nn.Parameter(value, requires_grad=False) if parameter else value)
    if tensors:
        raise ValueError(f"Unexpected ArtiFixer NF4 tensors: {list(tensors)}")
    return count


def load_packed(directory, nets, devices, keep_fp32, identity, manifest_sha256):
    """Restore two meta transformers from authenticated shards, without a dense checkpoint."""
    from safetensors.torch import load
    import torch

    root = Path(directory)
    file = root / "manifest.json"
    if root.is_symlink() or _file(file) > 1024**2:
        raise ValueError(f"Invalid ArtiFixer NF4 directory or manifest: {root}")
    raw = file.read_bytes()
    if hashlib.sha256(raw).hexdigest() != manifest_sha256:
        raise ValueError(f"ArtiFixer NF4 manifest SHA-256 mismatch: {file}")
    manifest = json.loads(raw)
    shards = manifest.pop("shards", None) if isinstance(manifest, dict) else None
    if not isinstance(shards, dict) or manifest != _contract(identity):
        raise ValueError("Incompatible ArtiFixer NF4 model, source, quantization or runtime")
    devices = tuple(map(torch.device, devices))
    if (len(nets) != 2 or len(devices) != 2 or nets[0] is nets[1]
            or (devices[0].type == "cuda" and devices[0] == devices[1])):
        raise ValueError("Expected two independent ArtiFixer replicas")
    layouts = [_layout(net) for net in nets]
    if (any(layout.keys() != shards.keys() for layout in layouts)
            or {p.name for p in root.iterdir()} != {"manifest.json", *shards}):
        raise ValueError(f"Incomplete or unexpected ArtiFixer NF4 shards: {root}")
    for name, receipt in shards.items():
        if not isinstance(receipt, dict) or _file(root / name) != receipt.get("size"):
            raise ValueError(f"Invalid ArtiFixer NF4 shard size: {name}")
    counts = [0, 0]
    for name, receipt in shards.items():
        raw = (root / name).read_bytes()
        if hashlib.sha256(raw).hexdigest() != receipt.get("sha256"):
            raise ValueError(f"ArtiFixer NF4 shard SHA-256 mismatch: {name}")
        tensors = load(raw)
        del raw
        for i, (net, device) in enumerate(zip(nets, devices, strict=True)):
            try:
                counts[i] += _restore_shard(net, device, keep_fp32, layouts[i][name], tensors.copy())
            except KeyError as error:
                raise ValueError(f"Incomplete ArtiFixer NF4 shard {name}: {error}") from error
        del tensors
    if counts != [PROJECTIONS, PROJECTIONS]:
        raise ValueError(f"Unexpected ArtiFixer NF4 projection counts: {counts}")
    return PROJECTIONS
