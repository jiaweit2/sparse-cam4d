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
ENV = RUNTIME / "env"
UV = RUNTIME / "bootstrap/bin/uv"
SUBMODULES = ROOT / "preprocess/submodules"
WEIGHTS = RUNTIME / "models"
MODEL_SIZE = (832, 480)
TRAIN_ITERATIONS = 30_000
PRESETS = {"turbo": 4, "balanced": 10, "quality": 50}
VIDEO_DEPS = {"av": "15.1.0", "pillow": "11.2.1"}
LIGHTX2V_REPO = "lightx2v/Wan2.1-I2V-14B-480P-StepDistill-CfgDistill-Lightx2v"
LIGHTX2V_FILE = "loras/Wan21_I2V_14B_lightx2v_cfg_step_distill_lora_rank64.safetensors"
LIGHTX2V_SIZE = 739_472_104
LIGHTX2V_SHA256 = "8833bd4fd7c8eabebf0bc8ee5cfaf47f4f310ce116928a02c1adf8941dd4b0f1"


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


def prepare_runtime(*, lightx2v):
    command("git", "submodule", "update", "--init", "--checkout", "--",
            "preprocess/submodules/VGGT", "preprocess/submodules/FrameCrafter")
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
    raise SystemExit("This preset requires a 24 GB GPU for FrameCrafter's 22 GiB offload limit.")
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
    os.environ["DIFFSYNTH_DOWNLOAD_SOURCE"] = "huggingface"
    os.environ["PYTHONPATH"] = f"{SUBMODULES}/FrameCrafter:{SUBMODULES}/VGGT"
    command(sys.executable, "-c", "from model import FrameCrafter; from vggt.models.vggt import VGGT")
    download_weights(lightx2v=lightx2v)


def download_weights(*, lightx2v):
    from huggingface_hub import hf_hub_download

    models = {
        "facebook/VGGT-1B": ("860abec7937da0a4c03c41d3c269c366e82abdf9", ["model.pt"]),
        "szqwu/FrameCrafter": ("e5b2f6481a33a04ed7251d243784e16dda01996f", ["framecrafter.safetensors"]),
        "Wan-AI/Wan2.1-T2V-1.3B": ("37ec512624d61f7aa208f7ea8140a131f93afc9a", [
            f"google/umt5-xxl/{name}" for name in
            ("special_tokens_map.json", "spiece.model", "tokenizer.json", "tokenizer_config.json")
        ]),
        "Wan-AI/Wan2.1-I2V-14B-480P": ("6b73f84e66371cdfe870c72acd6826e1d61cf279", [
            "models_t5_umt5-xxl-enc-bf16.pth", "Wan2.1_VAE.pth",
            "models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth",
            *(f"diffusion_pytorch_model-{i:05d}-of-00007.safetensors" for i in range(1, 8)),
        ]),
    }
    if lightx2v:
        models[LIGHTX2V_REPO] = ("9bedb7ceaf40d43b47d892382612ff157ca15c52", [LIGHTX2V_FILE])
    cached = sum(p.stat().st_size for repo, (_, files) in models.items()
                 for name in files if (p := WEIGHTS / repo / name).is_file())
    if shutil.disk_usage(RUNTIME).free + cached < 94_000_000_000 + (LIGHTX2V_SIZE if lightx2v else 0):
        raise RuntimeError("Insufficient disk for official weights and working space; see README")
    for repo, (revision, files) in models.items():
        print(f"Checking {repo} weights under {WEIGHTS}", flush=True)
        for filename in files:
            path = hf_hub_download(repo, filename, revision=revision, local_dir=WEIGHTS / repo)
            if repo == LIGHTX2V_REPO:
                with open(path, "rb") as src:
                    if hashlib.file_digest(src, "sha256").hexdigest() != LIGHTX2V_SHA256:
                        raise RuntimeError(f"Failed LightX2V SHA-256 verification; remove {path} and retry")
