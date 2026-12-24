#!/usr/bin/env python3
"""Prefetch SparseCam4D models. No GPU or pip required."""
import argparse
import fcntl
import hashlib
from http.client import HTTPException
import json
import os
from pathlib import Path
import shutil
import sys
from typing import NamedTuple
from urllib.request import Request, urlopen


WEIGHTS = Path(os.environ.get("SPARSECAM4D_MODEL_DIR") or "~/.cache/sparsecam4d/models").expanduser().resolve()
TORCH_HOME = WEIGHTS / "torch"
VGGT_REPO = "facebook/VGGT-1B"
VGGT_REVISION = "860abec7937da0a4c03c41d3c269c366e82abdf9"
VGGT_DIR = WEIGHTS / VGGT_REPO / VGGT_REVISION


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
    *hub_files(VGGT_REPO, VGGT_REVISION, [
        ("model.pt", 5026874952, "d15bf50a8615c8225ed48b51ea5cac673d82442ec0309036df555a053253afe0"),
    ]),
)
ALEXNET = Asset(TORCH_HOME / "hub/checkpoints/alexnet-owt-7be5be79.pth",
                "https://download.pytorch.org/models/alexnet-owt-7be5be79.pth", 244408911,
                "7be5be791159472b1fbf3c69796f7cb30dca7ad8466c2df70058c37116cdee02")


# Shared by dual-T4 training view generation and opt-in post-training repair.
ARTIFIXER_MODEL = "14b"
ARTIFIXER_CODE = "753543c2b39090c54517b8ed59f7f7c72fffbd6d"
ARTIFIXER_REVISION = "4d82a1472e8cae0e7b40a96c7fdda6c35cc2f5fc"
WAN21_14B_REPO = "Wan-AI/Wan2.1-T2V-14B-Diffusers"
WAN21_14B_REVISION = "38ec498cb3208fb688890f8cc7e94ede2cbd7f68"
WAN21_14B_DIR = WEIGHTS / WAN21_14B_REPO / WAN21_14B_REVISION
ARTIFIXER_SOURCE = Asset(
    WEIGHTS / "nv-tlabs/ArtiFixer" / ARTIFIXER_CODE / "source.tar.gz",
    f"https://api.github.com/repos/nv-tlabs/ArtiFixer/tarball/{ARTIFIXER_CODE}",
    1717662, "5f52be235d7983e8b5a292592114a3831ad98a14bda69627dd0e398c66bfbe33",
)
ARTIFIXER_14B_CHECKPOINT, = hub_files("nvidia/ArtiFixer", ARTIFIXER_REVISION, [
    ("artifixer-14b.pt", 67644337412, "c1a6d31fb849211d4c682a28b40980549cd8f807ee309e7bc0141a336ffcd16b"),
])
WAN21_14B_CONFIG, = hub_files(WAN21_14B_REPO, WAN21_14B_REVISION, [
    ("transformer/config.json", 466, "2992fe554957b20824172ebcb91070286fa4a35d94bd9a1c806cee136539719c"),
])
ARTIFIXER_NF4_IDENTITY = dict(source=ARTIFIXER_CODE, checkpoint=ARTIFIXER_REVISION, wan21=WAN21_14B_REVISION,
                             weights_sha256=ARTIFIXER_14B_CHECKPOINT.sha256, config_sha256=WAN21_14B_CONFIG.sha256)
ARTIFIXER_14B_ASSETS = (
    ARTIFIXER_SOURCE, ARTIFIXER_14B_CHECKPOINT, WAN21_14B_CONFIG,
    *hub_files(WAN21_14B_REPO, WAN21_14B_REVISION, [
        ("vae/config.json", 724, "f0c1cc1d7decb5badc384f54691746a27a9aeff49f7ebca974e583389342d527"),
        ("vae/diffusion_pytorch_model.safetensors", 507591892, "d6e524b3fffede1787a74e81b30976dce5400c4439ba64222168e607ed19e793"),
        ("tokenizer/special_tokens_map.json", 7079, "456b58fd240a06c743a7c2cf8008bec501240d68ebd1fc4018ea569505fea270"),
        ("tokenizer/spiece.model", 4548313, "e3909a67b780650b35cf529ac782ad2b6b26e6d1f849d3fbb6a872905f452458"),
        ("tokenizer/tokenizer.json", 16837459, "20a46ac256746594ed7e1e3ef733b83fbc5a6f0922aa7480eda961743de080ef"),
        ("tokenizer/tokenizer_config.json", 61758, "1d8d2a216bf8e70ac15b7ddcea566c4dd0433c024b39a58ca5e4c66bd78defbd"),
        ("text_encoder/config.json", 854, "4087b6192155a4643f6d29fd326c4610103130674011ef4d0a53f8bce5de967d"),
        ("text_encoder/model.safetensors.index.json", 22476, "8af791f24a6447aa30c95786f40adf23d3c9df97470d2f36159c8f1113f120b4"),
        ("text_encoder/model-00001-of-00005.safetensors", 4972389712, "c0ef3a140898e228a3520c9adec60743d2e8e5b3d229651bb37f1a3921919f99"),
        ("text_encoder/model-00002-of-00005.safetensors", 4899225672, "481c7b2b39771c44df6dd8d13ee12ed072d731b4a650bd092885d4d52db229ad"),
        ("text_encoder/model-00003-of-00005.safetensors", 4966309504, "f93148bcc04052a169e1e49bfcf6125df6cf9bf243cb9c627da75266cf8e35c3"),
        ("text_encoder/model-00004-of-00005.safetensors", 4999880704, "a451792c739c05bca4606190cc2dd16731411bac03b4cf6aacc5767321f857c9"),
        ("text_encoder/model-00005-of-00005.safetensors", 2885866152, "7e76e18d224531b8197a46231cb53daf7f2f6ca707130252becf933026ac4eea"),
    ]),
)
# The small UMT5 config still authenticates the expected embedding width on a cache hit.
ARTIFIXER_TEXT_ASSETS = tuple(a for a in ARTIFIXER_14B_ASSETS if a.path.parent.name == "tokenizer"
                              or (a.path.parent.name == "text_encoder" and a.path.name != "config.json"))

# NVIDIA's MoGe-2 inference revision and its utils3d dependency. The original
# Ruicheng weight repository has moved to Microsoft's Hugging Face account.
MOGE_CODE = "07444410f1e33f402353b99d6ccd26bd31e469e8"
UTILS3D_CODE = "3fab839f0be9931dac7c8488eb0e1600c236e183"
MOGE_REPO = "microsoft/moge-2-vitl-normal"
MOGE_REVISION = "645fabb53d03bef4aba84af20855c47b5dc0fe50"
MOGE_SOURCE = Asset(
    WEIGHTS / "microsoft/MoGe" / MOGE_CODE / "source.tar.gz",
    f"https://codeload.github.com/microsoft/MoGe/tar.gz/{MOGE_CODE}",
    11010014, "08e5fcbaa4421a0e3e284ac7e3196965904677bb479c29b19c95ead47407f734",
)
UTILS3D_SOURCE = Asset(
    WEIGHTS / "EasternJournalist/utils3d" / UTILS3D_CODE / "source.tar.gz",
    f"https://codeload.github.com/EasternJournalist/utils3d/tar.gz/{UTILS3D_CODE}",
    156102, "f1f167b1f68809bea391a66dd0d2ad0e14f7382cbddf087b655181c31a285abb",
)
MOGE_CHECKPOINT, = hub_files(MOGE_REPO, MOGE_REVISION, [
    ("model.pt", 1323815904, "280741fd09bc3f403ccff9967784c2a391b52d2c0742ae3efdb21d9f90cc1a01"),
])
MOGE_ASSETS = (MOGE_SOURCE, UTILS3D_SOURCE, MOGE_CHECKPOINT)


def nf4_cache():
    """No cache by default. A new export and a pinned read-only import are mutually exclusive."""
    path = os.environ.get("SPARSECAM4D_NF4_CACHE")
    digest = os.environ.get("SPARSECAM4D_NF4_SHA256")
    if not path:
        if digest is not None:
            raise ValueError("Set SPARSECAM4D_NF4_CACHE with SPARSECAM4D_NF4_SHA256")
        return None, None
    directory = Path(path).expanduser()
    if not directory.is_absolute() or directory.is_symlink():
        raise ValueError("Use an absolute, unlinked SPARSECAM4D_NF4_CACHE directory")
    if digest is None:
        if directory.exists():
            raise ValueError("For an existing private cache supply its trusted SPARSECAM4D_NF4_SHA256")
    else:
        manifest = directory / "manifest.json"
        if (manifest.is_symlink() or not manifest.is_file() or manifest.stat().st_nlink != 1
                or manifest.stat().st_size > 1024**2):
            raise ValueError(f"Missing or invalid private NF4 manifest: {manifest}")
        raw = manifest.read_bytes()
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError(f"ArtiFixer NF4 manifest SHA-256 mismatch: {manifest}")
        info = json.loads(raw)
        if (not isinstance(info, dict) or info.get("format") != "artifixer-14b-nf4-v1"
                or info.get("identity") != ARTIFIXER_NF4_IDENTITY):
            raise ValueError(f"Different ArtiFixer model in {manifest}")
        # The loader checks the full runtime contract and hashes each shard as it is consumed.
        shards = info.get("shards")
        names = {"core.safetensors", *(f"block-{i:02d}.safetensors" for i in range(40))}
        if (not isinstance(shards, dict) or shards.keys() != names
                or {p.name for p in directory.iterdir()} != {"manifest.json", *names}):
            raise ValueError(f"Incomplete or unexpected ArtiFixer NF4 shards: {directory}")
        for name, receipt in shards.items():
            file = directory / name
            if (not isinstance(receipt, dict) or file.is_symlink() or not file.is_file()
                    or file.stat().st_nlink != 1 or not file.stat().st_size
                    or file.stat().st_size != receipt.get("size")):
                raise ValueError(f"Missing, linked or incomplete ArtiFixer NF4 shard: {file}")
    return directory, digest


def prompt_cache():
    path = os.environ.get("SPARSECAM4D_PROMPT_CACHE")
    if not path:
        return None
    directory = Path(path).expanduser()
    if not directory.is_absolute() or directory.is_symlink() or not directory.is_dir():
        raise ValueError("Use an existing absolute, unlinked SPARSECAM4D_PROMPT_CACHE directory")
    return directory


def artifixer_assets():
    _, digest = nf4_cache()
    prompts = prompt_cache()
    return tuple(a for a in ARTIFIXER_14B_ASSETS if not (
        (digest is not None and a == ARTIFIXER_14B_CHECKPOINT) or (prompts is not None and a in ARTIFIXER_TEXT_ASSETS)))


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
    request = Request(asset.url, headers={"User-Agent": "SparseCam4D"})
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


def download_weights():
    download_assets(ASSETS)


def download_assets(assets):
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
    preset = parser.add_mutually_exclusive_group()
    preset.add_argument("--vggt-only", action="store_true", help="Only VGGT for real-camera training (default)")
    preset.add_argument("--alexnet", action="store_true", help="Only AlexNet for optional benchmark LPIPS")
    preset.add_argument("--moge", action="store_true",
                        help="Only MoGe-2 for automatic ArtiFixer camera scale (CC BY-NC-SA 4.0)")
    preset.add_argument("--artifixer", nargs="?", const=ARTIFIXER_MODEL, choices=(ARTIFIXER_MODEL,),
                        help="NVIDIA ArtiFixer and Wan2.1 14B components (noncommercial R&D only)")
    args = parser.parse_args()
    if args.artifixer:
        try:
            assets = artifixer_assets()
        except (OSError, ValueError) as error:
            parser.error(str(error))
    elif args.moge:
        assets = MOGE_ASSETS
    else:
        assets = (ALEXNET,) if args.alexnet else ASSETS
    if args.list:
        for file in assets:
            print(f"{file.size:>14,}  {file.path}")
        print(f"Total: {sum(file.size for file in assets):,} bytes")
    else:
        try:
            download_assets(assets)
        except (OSError, RuntimeError) as error:
            sys.exit(f"SparseCam4D stopped: {error}")
        except KeyboardInterrupt:
            sys.exit("Download interrupted. Rerun to resume.")
