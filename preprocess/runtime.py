"""User-local bootstrap for the video workflow. No system installs or shell commands."""
import hashlib
from importlib import metadata
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import sysconfig
import tarfile
from tempfile import TemporaryDirectory
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / ".sparsecam4d"
ENV = RUNTIME / "wan22-5b-env"
UV = RUNTIME / "bootstrap/bin/uv"
SUBMODULES = ROOT / "preprocess/submodules"
WEIGHTS = RUNTIME / "models"
CAPTURE_SIZE = (832, 480)
CLIP_FRAMES = 17
TRAIN_ITERATIONS = 30_000
VIDEO_DEPS = {"av": "15.1.0", "pillow": "11.2.1"}
WAN_REPO = "Wan-AI/Wan2.2-TI2V-5B-Diffusers"
WAN_REVISION = "b8fff7315c768468a5333511427288870b2e9635"
WAN_DIR = WEIGHTS / WAN_REPO / WAN_REVISION


def command(*args):
    subprocess.run(args, cwd=ROOT, check=True)


def ensure_python(check_input):
    if not check_input and (sys.platform != "linux" or platform.machine() != "x86_64"):
        raise RuntimeError("Training requires x86-64 Ubuntu with NVIDIA CUDA. Use --check-input for CPU only.")
    if check_input:
        try:
            if all(metadata.version(k) == v for k, v in VIDEO_DEPS.items()):
                return
        except metadata.PackageNotFoundError:
            pass  # Bootstrap just the decoder below.
    else:
        for tool in ("git", "gcc", "g++", "nvidia-smi"):
            if not shutil.which(tool):
                raise RuntimeError(f"Missing {tool}: install Git, build-essential and the NVIDIA driver (see README)")
        if int(subprocess.check_output(["gcc", "-dumpversion"]).split(b".")[0]) not in range(9, 14):
            raise RuntimeError("CUDA 12.4 needs a supported GCC/G++ pair (use Ubuntu GCC 11-13)")
        if " " in str(ROOT):
            raise ValueError("Clone into a path without spaces for the CUDA/Ninja build")
    if Path(sys.prefix) == ENV:
        if check_input:
            raise RuntimeError("Decoder environment incomplete. Re-run with system python3 to repair it.")
        command("nvidia-smi", "-L")
        return
    if not UV.exists():
        command(sys.executable, "-m", "venv", UV.parents[1])
        command(UV.parent / "python", "-m", "pip", "install", "uv==0.8.22")
    python = ENV / "bin/python"
    if not python.exists():
        command(UV, "venv", "--python", "3.11.13", ENV)
    command(UV, "pip", "install", "--python", python, *(f"{k}=={v}" for k, v in VIDEO_DEPS.items()))
    os.environ.pop("PYTHONPATH", None)
    os.execv(python, [str(python), str(ROOT / "run.py"), *sys.argv[1:]])


# NVIDIA CUDA 12.4.1 redistributables, verified against redistrib_12.4.1.json.
CUDA_PACKAGES = {
    "cuda_nvcc": ("12.4.131", "7ffba1ada0e4b8c17e451ac7a60d386aa2642ecd08d71202a0b100c98bd74681"),
    "cuda_cudart": ("12.4.127", "0483bff9a36e7a44465db3cd42874f6f70f019297dcf803fbefcbf58d7448c8f"),
    "cuda_cccl": ("12.4.127", "e1636f27a142d24e73dfd831c54bbf5575b498fd5900648d7372fae46f824fdf"),
}


def cuda_toolkit():
    target = RUNTIME / "cuda-12.4.1"
    if not target.exists():
        with TemporaryDirectory(dir=RUNTIME) as tmp:
            for name, (version, digest) in CUDA_PACKAGES.items():
                package = f"{name}-linux-x86_64-{version}-archive"
                url = f"https://developer.download.nvidia.com/compute/cuda/redist/{name}/linux-x86_64/{package}.tar.xz"
                archive = Path(tmp) / "package.tar.xz"
                print(f"Installing local {name} {version}", flush=True)
                with urlopen(url, timeout=120) as response, archive.open("wb") as dest:
                    shutil.copyfileobj(response, dest)
                with archive.open("rb") as src:
                    if hashlib.file_digest(src, "sha256").hexdigest() != digest:
                        raise RuntimeError(f"Failed SHA-256 verification for {name}")
                with tarfile.open(archive) as tar:
                    tar.extractall(tmp, filter="data")
                shutil.copytree(Path(tmp) / package, Path(tmp) / "cuda", dirs_exist_ok=True, symlinks=True)
            (Path(tmp) / "cuda").rename(target)
    os.environ["CUDA_HOME"] = str(target)
    os.environ["PATH"] = f"{ENV}/bin:{target}/bin:{os.environ['PATH']}"
    # ATen also includes cuBLAS, cuSPARSE and cuSOLVER headers from Torch's wheels.
    nvidia = Path(sysconfig.get_path("purelib")) / "nvidia"
    os.environ["CPATH"] = ":".join(map(str, [target / "include", *sorted(nvidia.glob("*/include"))]))
    os.environ["TORCH_EXTENSIONS_DIR"] = str(RUNTIME / "extensions")
    os.environ.setdefault("MAX_JOBS", "2")
    command(target / "bin/nvcc", "--version")


def prepare_runtime():
    command("git", "submodule", "update", "--init", "--checkout", "--", "preprocess/submodules/VGGT")
    lock = ROOT / "preprocess/video.lock"
    install = [UV, "pip", "install", "--python", sys.executable]
    command(*install, "-r", lock)
    command(sys.executable, "-c", """
import torch
if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
    raise SystemExit("CUDA 12.4 / BF16 unavailable. Check the NVIDIA driver and CUDA_VISIBLE_DEVICES.")
gpu = torch.cuda.get_device_properties(0)
print(gpu)
if gpu.total_memory < 23 * 1024**3:
    raise SystemExit("The staged Wan2.2 5B and native training workflow requires a 24 GB GPU.")
""")
    cuda_toolkit()
    native = ROOT / "simple-knn"
    digest = hashlib.sha256(lock.read_bytes())
    for path in sorted(native.iterdir()):
        if path.suffix in (".cu", ".h", ".cpp", ".py"):
            digest.update(path.read_bytes())
    stamp = ENV / ".native-build"
    if not stamp.exists() or stamp.read_text() != digest.hexdigest():
        command(*install, "--no-build-isolation", "--no-deps", "--reinstall", native)
    # This import builds the repository's JIT rasterizer. Fail before downloading Wan.
    command(sys.executable, "-c", """
import train
from torchvision.models import AlexNet_Weights
AlexNet_Weights.IMAGENET1K_V1.get_state_dict(progress=True, check_hash=True)
""")
    stamp.write_text(digest.hexdigest())
    os.environ["PYTHONPATH"] = str(SUBMODULES / "VGGT")
    command(sys.executable, "-c", "from preprocess.wan import WanRefiner; from vggt.models.vggt import VGGT")
    download_weights()


def download_weights():
    from huggingface_hub import hf_hub_download

    models = {
        "facebook/VGGT-1B": ("860abec7937da0a4c03c41d3c269c366e82abdf9", WEIGHTS / "facebook/VGGT-1B", ["model.pt"]),
        WAN_REPO: (WAN_REVISION, WAN_DIR, [
            "model_index.json", "scheduler/scheduler_config.json",
            "tokenizer/special_tokens_map.json", "tokenizer/spiece.model",
            "tokenizer/tokenizer.json", "tokenizer/tokenizer_config.json",
            "text_encoder/config.json", "text_encoder/model.safetensors.index.json",
            *(f"text_encoder/model-{i:05d}-of-00003.safetensors" for i in range(1, 4)),
            "transformer/config.json", "transformer/diffusion_pytorch_model.safetensors.index.json",
            *(f"transformer/diffusion_pytorch_model-{i:05d}-of-00005.safetensors" for i in range(1, 6)),
            "vae/config.json", "vae/diffusion_pytorch_model.safetensors",
        ]),
    }
    cached = sum(p.stat().st_size for _, folder, files in models.values()
                 for name in files if (p := folder / name).is_file())
    if shutil.disk_usage(RUNTIME).free + cached < 44_000_000_000:
        raise RuntimeError("Insufficient disk for official weights and working space; see README")
    for repo, (revision, folder, files) in models.items():
        print(f"Checking {repo} weights under {folder}", flush=True)
        for filename in files:
            hf_hub_download(repo, filename, revision=revision, local_dir=folder)
