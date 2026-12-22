#!/usr/bin/env python3
"""Prefetch VGGT alone or the full SparseCam4D Wan preset. No GPU or pip required."""
import argparse
import fcntl
import hashlib
from http.client import HTTPException
import os
from pathlib import Path
import shutil
import sys
from typing import NamedTuple
from urllib.request import Request, urlopen


WEIGHTS = Path(os.environ.get("SPARSECAM4D_MODEL_DIR") or "~/.cache/sparsecam4d/models").expanduser().resolve()
TORCH_HOME = WEIGHTS / "torch"
WAN_REPO = "Wan-AI/Wan2.2-TI2V-5B-Diffusers"
WAN_REVISION = "b8fff7315c768468a5333511427288870b2e9635"
WAN_DIR = WEIGHTS / WAN_REPO / WAN_REVISION
LORA_REPO = "Perflow-Shuai/Wan2.2-5B-NonAR-DMD-4Step-LoRA-r64-iter1600"
LORA_REVISION = "3e23ff0e949cec32c3dce7213fc55e182c9f142c"
LORA_DIR = WEIGHTS / LORA_REPO / LORA_REVISION
WAN_CAPTURE = dict(model=WAN_REPO, revision=WAN_REVISION, lora=LORA_REPO, lora_revision=LORA_REVISION)
VGGT_REPO = "facebook/VGGT-1B"
VGGT_REVISION = "860abec7937da0a4c03c41d3c269c366e82abdf9"
VGGT_DIR = WEIGHTS / VGGT_REPO / VGGT_REVISION


def check_wan_capture(capture, *, wan):
    # Earlier real and consensus captures also pinned these revisions.
    if (wan or WAN_CAPTURE.keys() & capture.keys()) and not WAN_CAPTURE.items() <= capture.items():
        raise ValueError("Expected the pinned Wan2.2 TI2V-5B + NonAR DMD LoRA settings in capture.json")


class Asset(NamedTuple):
    path: Path
    url: str
    size: int
    sha256: str


def hub_files(repo, revision, files):
    for name, size, digest in files:
        yield Asset(WEIGHTS / repo / revision / name,
                    f"https://huggingface.co/{repo}/resolve/{revision}/{name}", size, digest)


ASSETS = (
    *hub_files(LORA_REPO, LORA_REVISION, [
        ("adapter_config.json", 9347, "f26cab5a61c597e236277b3c2fa3cc4ecda6c456ec8c9be3d9caed3d1099a781"),
        ("inference_overrides.yaml", 343, "8297f559743987acdb1867f41675fc9a9ce1499e392f9709d1362c69a628db70"),
        ("adapter_model.safetensors", 644949280, "da4a75094b4afdf5fbdf47a07530151b9ef47f2fffebc4c8675683ad049c32dc"),
    ]),
    *hub_files(WAN_REPO, WAN_REVISION, [
        ("model_index.json", 499, "6a72faeb564b0e894aea8fc4ef27241106eb739e8584e869b61589a65473add7"),
        ("scheduler/scheduler_config.json", 820, "571a3eed68bcd943a61b9fea8efa9e141472216ada59f928c8b5128ce24b32e0"),
        ("text_encoder/config.json", 855, "a2bcb24699f6c009a2427432bdd483ef8b2b42a712abc9503759cdc77d171f07"),
        ("text_encoder/model.safetensors.index.json", 22476, "31c4c7bcce679eaa0dd4667462394ddb013dc2f748e0bffc893dc9146a320dab"),
        ("text_encoder/model-00001-of-00003.safetensors", 4935812536, "a8e861969c7433e707cc5a74065d795d36cca07ec96eb6763eb4083df7248f58"),
        ("text_encoder/model-00002-of-00003.safetensors", 4983103192, "d57d948ece4837d850b7a859a4415121d57cacf8b9ee1d4db200c67f592902d7"),
        ("text_encoder/model-00003-of-00003.safetensors", 1442935480, "0da9ee284e21d1406df708788db1d502d95d75f69faa25cd26151bf8829b7c5f"),
        ("tokenizer/special_tokens_map.json", 7079, "456b58fd240a06c743a7c2cf8008bec501240d68ebd1fc4018ea569505fea270"),
        ("tokenizer/spiece.model", 4548313, "e3909a67b780650b35cf529ac782ad2b6b26e6d1f849d3fbb6a872905f452458"),
        ("tokenizer/tokenizer.json", 16837459, "20a46ac256746594ed7e1e3ef733b83fbc5a6f0922aa7480eda961743de080ef"),
        ("tokenizer/tokenizer_config.json", 61758, "1d8d2a216bf8e70ac15b7ddcea566c4dd0433c024b39a58ca5e4c66bd78defbd"),
        ("transformer/config.json", 495, "dc00d9866e72cf77db6b531aaa33be4dc7148fef9338442bd0ae9181f7075e9b"),
        ("transformer/diffusion_pytorch_model.safetensors.index.json", 73297,
         "d6c1f72d86fbddef8fb5ef1c03f5b56b2bfdb6ae58032db98c6019fd1dae9021"),
        ("transformer/diffusion_pytorch_model-00001-of-00005.safetensors", 4978254344,
         "511bec832a201caa410d09c5ce7dbbf8ad2708c345d82038f684fc74cce982be"),
        ("transformer/diffusion_pytorch_model-00002-of-00005.safetensors", 4846784976,
         "7c42724912b1911429125dc50c0e9a49ccbada5a601b657d4ed2e15e7597c193"),
        ("transformer/diffusion_pytorch_model-00003-of-00005.safetensors", 4972658392,
         "e9c3d0c76de786566382f8258101fea973ae37681c6e9fe0e5fe1fb93b806424"),
        ("transformer/diffusion_pytorch_model-00004-of-00005.safetensors", 4846785080,
         "a331121771790939678db6f585553fd5184609f7d02593c699a4d241b0d834c5"),
        ("transformer/diffusion_pytorch_model-00005-of-00005.safetensors", 354751840,
         "78b655685c47efdb2349f36826bb101264e9f212a16325d584aeb5f53c88e719"),
        ("vae/config.json", 1701, "d996c340fe9a7df5d7371f76a7d8d6956f6c98256080074d8434fa5eeac11360"),
        ("vae/diffusion_pytorch_model.safetensors", 2818777808, "62cd18f19438e35b32ac63020e2852f566e9b02f46b6cdbd87972a356e3c6f4b"),
    ]),
    *hub_files(VGGT_REPO, VGGT_REVISION, [
        ("model.pt", 5026874952, "d15bf50a8615c8225ed48b51ea5cac673d82442ec0309036df555a053253afe0"),
    ]),
    Asset(TORCH_HOME / "hub/checkpoints/alexnet-owt-7be5be79.pth",
          "https://download.pytorch.org/models/alexnet-owt-7be5be79.pth", 244408911,
          "7be5be791159472b1fbf3c69796f7cb30dca7ad8466c2df70058c37116cdee02"),
)


def verify(asset, path):
    if path.stat().st_size != asset.size:
        raise RuntimeError(f"Wrong size: {path}. Move it aside and rerun.")
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(4 * 1024**2), b""):
            digest.update(chunk)
    if digest.hexdigest() != asset.sha256:
        raise RuntimeError(f"SHA-256 mismatch: {path}. Move it aside and rerun.")


def fetch(asset, partial, offset):
    request = Request(asset.url, headers={"User-Agent": "SparseCam4D/wan22-5b"})
    if offset:
        request.add_header("Range", f"bytes={offset}-")
    with urlopen(request, timeout=120) as response:
        if response.status == 200:
            offset = 0  # Some hosts ignore Range; never append a second full file.
        elif response.status != 206 or response.headers.get("Content-Range") != (
                f"bytes {offset}-{asset.size - 1}/{asset.size}"):
            raise RuntimeError(f"Invalid response range for {asset.path}")
        with partial.open("ab" if offset else "wb") as dest:
            next_progress = offset + 256 * 1024**2
            while chunk := response.read(4 * 1024**2):
                if dest.tell() + len(chunk) > asset.size:
                    raise RuntimeError(f"Oversized response for {asset.path}")
                dest.write(chunk)
                if dest.tell() >= next_progress:
                    print(f"  {dest.tell() / asset.size:.0%}", flush=True)
                    next_progress += 256 * 1024**2
    if partial.stat().st_size != asset.size:
        raise RuntimeError(f"Incomplete download: {partial}. Rerun to resume.")


def required_assets(*, training_only=False, wan=True, lpips=True):
    for asset in ASSETS:
        if TORCH_HOME in asset.path.parents:
            if lpips:
                yield asset
        elif not training_only and (wan or VGGT_DIR in asset.path.parents):
            yield asset


def download_weights(*, training_only=False, wan=True, lpips=True):
    assets = list(required_assets(training_only=training_only, wan=wan, lpips=lpips))
    if not assets:
        return
    print(f"SparseCam4D model cache: {WEIGHTS}", flush=True)
    WEIGHTS.mkdir(parents=True, exist_ok=True)
    with (WEIGHTS / ".download.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        pending = []
        for asset in assets:
            partial = asset.path.with_name(asset.path.name + ".part")
            if asset.path.is_symlink() or partial.is_symlink():
                raise RuntimeError(f"Refusing a symlink at {asset.path} or its partial download")
            if asset.path.exists():
                print(f"Verifying {asset.path.name}", flush=True)
                verify(asset, asset.path)
                continue
            offset = partial.stat().st_size if partial.exists() else 0
            if offset > asset.size:
                raise RuntimeError(f"Oversized partial file: {partial}. Move it aside and rerun.")
            pending.append((asset, partial, offset))
        needed = sum(asset.size - offset for asset, _, offset in pending)
        free = shutil.disk_usage(WEIGHTS).free
        if needed > free:
            raise RuntimeError(f"Insufficient disk at {WEIGHTS}: need {needed:,} bytes, {free:,} free")
        for i, (asset, partial, offset) in enumerate(pending, 1):
            print(f"[{i}/{len(pending)}] {asset.path.name} ({asset.size - offset:,} bytes remaining)", flush=True)
            asset.path.parent.mkdir(parents=True, exist_ok=True)
            if offset < asset.size:
                try:
                    fetch(asset, partial, offset)
                except (OSError, HTTPException) as error:
                    raise RuntimeError(f"Download failed for {asset.url}: {error}. Rerun to resume.") from error
            verify(asset, partial)
            partial.replace(asset.path)
    print(f"Verified {len(assets)} model files in {WEIGHTS}.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", action="store_true", help="Show the cache paths and sizes without downloading")
    parser.add_argument("--vggt-only", action="store_true", help="Only the geometry model for real, consensus or direct runs")
    args = parser.parse_args()
    if args.list:
        assets = list(required_assets(wan=not args.vggt_only, lpips=not args.vggt_only))
        for file in assets:
            print(f"{file.size:>14,}  {file.path}")
        print(f"Total: {sum(file.size for file in assets):,} bytes")
    else:
        try:
            download_weights(wan=not args.vggt_only, lpips=not args.vggt_only)
        except (OSError, RuntimeError) as error:
            sys.exit(f"SparseCam4D stopped: {error}")
        except KeyboardInterrupt:
            sys.exit("Download interrupted. Rerun to resume.")
