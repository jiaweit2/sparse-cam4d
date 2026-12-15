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

from download_models import TORCH_HOME, WEIGHTS, download_weights
from utils.checkpoints import MILESTONES


ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / ".sparsecam4d"
ENV = RUNTIME / "wan22-5b-t4-env"
CUDA_ARCH = "7.5"
UV = RUNTIME / "bootstrap/bin/uv"
SUBMODULES = ROOT / "preprocess/submodules"
CAPTURE_SIZE = (1280, 720)
CLIP_FRAMES = 17
TRAIN_ITERATIONS = MILESTONES[-1]
VIDEO_DEPS = {"av": "15.1.0", "pillow": "11.2.1"}


def capture_settings(capture=None):
    """Freeze preprocessing choices per scene. Missing fields mean the original 720p pipeline."""
    settings = {}
    for key, choices, legacy in (
        ("vggt_edge", (518, 672), 518),
        ("projection", ("auto", "cpu", "cuda"), "cpu"),
        ("wan_precision", ("fp32", "fp16"), "fp32"),
        ("wan_tile", ("auto", "256"), "256"),
    ):
        variable = f"SPARSECAM4D_{key.upper()}"
        saved = choices[0] if capture is None else capture.get(key, legacy)
        if type(saved) is not type(legacy) or saved not in choices:
            raise ValueError(f"Invalid {key} in capture.json: {saved!r}")
        raw = os.environ.get(variable, str(saved))
        if raw not in map(str, choices):
            raise ValueError(f"Set {variable} to one of {choices}")
        if capture is not None and raw != str(saved):
            raise ValueError(f"{variable} conflicts with saved {key}={saved}. "
                             "Unset it to resume or use a fresh output for different settings.")
        settings[key] = type(legacy)(raw)
    return settings


def training_flag(name, default=False):
    variable = f"SPARSECAM4D_{name}"
    value = os.environ.get(variable, "1" if default else "0")
    if value not in ("0", "1"):
        raise ValueError(f"Set {variable} to 0 or 1.")
    return value == "1"


def require_capture_size(capture, scene):
    if not isinstance(capture, dict) or capture.get("capture_size") != list(CAPTURE_SIZE):
        raise ValueError(f"Missing or incompatible 1280x720 capture profile in {scene}. "
                         "Keep the old scene and use a fresh --output path. "
                         "On Kaggle, save the old output and start a fresh session without --restore.")
    return capture_settings(capture)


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
    os.environ["TORCH_EXTENSIONS_DIR"] = str(RUNTIME / "extensions-t4")
    os.environ["TORCH_CUDA_ARCH_LIST"] = CUDA_ARCH
    os.environ.setdefault("MAX_JOBS", "1")
    command(target / "bin/nvcc", "--version")


def refinement_workers():
    import torch

    count = torch.cuda.device_count() if torch.cuda.is_available() else 0
    if not count:
        raise RuntimeError("CUDA 12.4 unavailable. Check the NVIDIA driver and CUDA_VISIBLE_DEVICES.")
    return min(2, count)


def check_cuda(device=0):
    import torch

    gpu = torch.cuda.get_device_properties(device)
    free, _ = torch.cuda.mem_get_info(device)
    arch = f"{gpu.major}.{gpu.minor}"
    print(f"cuda:{device} {gpu.name}, SM {arch}: {free // 2**20} MiB free of "
          f"{gpu.total_memory // 2**20} MiB", flush=True)
    # A 16 GB T4 typically exposes 15,360 MiB, less driver reservations.
    if arch != CUDA_ARCH or gpu.total_memory < 14.5 * 1024**3:
        raise RuntimeError(f"Expected a 16 GB Tesla T4 (SM 7.5) at cuda:{device}. Select T4s with CUDA_VISIBLE_DEVICES.")
    if free < 13.5 * 1024**3:
        raise RuntimeError(f"Free other GPU workloads on cuda:{device} (need at least 13.5 GiB free per T4).")


def training_workers():
    mode = os.environ.get("SPARSECAM4D_TRAIN_GPUS", "1")
    if mode not in ("1", "auto"):
        raise ValueError("Set SPARSECAM4D_TRAIN_GPUS to 1 or auto.")
    return refinement_workers() if mode == "auto" else 1


def training_memory_mode():
    mode = os.environ.get("SPARSECAM4D_TRAIN_MEMORY", "auto")
    if mode not in ("auto", "conservative"):
        raise ValueError("Set SPARSECAM4D_TRAIN_MEMORY to auto or conservative.")
    return mode


def preflight_cuda(training_only):
    training_memory_mode()
    for flag in ("PREFETCH", "COMPILE", "OVERLAP"):
        training_flag(flag)
    visible = refinement_workers()
    workers = max(training_workers(), 1 if training_only else visible)
    for device in range(workers):
        check_cuda(device)


def turing_attention():
    from torch.nn.attention import SDPBackend, sdpa_kernel

    return sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH])


def prepare_runtime(training_only=False):
    if not training_only:
        command("git", "submodule", "update", "--init", "--checkout", "--", "preprocess/submodules/VGGT")
    lock = ROOT / "preprocess/video.lock"
    install = [UV, "pip", "install", "--python", sys.executable]
    command(*install, "-r", lock)
    # Prefer the pinned wheel libraries to a notebook image's system CUDA toolkit.
    nvidia = Path(sysconfig.get_path("purelib")) / "nvidia"
    libraries = [str(path) for path in sorted(nvidia.glob("*/lib"))]
    if os.environ.get("LD_LIBRARY_PATH"):
        libraries.append(os.environ["LD_LIBRARY_PATH"])
    os.environ["LD_LIBRARY_PATH"] = ":".join(libraries)
    command(sys.executable, "-c", f"from preprocess.runtime import preflight_cuda; preflight_cuda({training_only})")
    cuda_toolkit()
    native = ROOT / "simple-knn"
    digest = hashlib.sha256(lock.read_bytes())
    digest.update(CUDA_ARCH.encode())
    for path in sorted(native.iterdir()):
        if path.suffix in (".cu", ".h", ".cpp", ".py"):
            digest.update(path.read_bytes())
    stamp = ENV / ".native-build"
    if not stamp.exists() or stamp.read_text() != digest.hexdigest():
        command(*install, "--no-build-isolation", "--no-deps", "--reinstall", native)
    os.environ["SPARSECAM4D_MODEL_DIR"] = str(WEIGHTS)
    os.environ["TORCH_HOME"] = str(TORCH_HOME)
    # Diffusers reads this at import. Map one checkpoint shard at a time.
    os.environ["HF_ENABLE_PARALLEL_LOADING"] = "0"
    os.environ["DIFFUSERS_ATTN_BACKEND"] = "native"
    if training_flag("COMPILE"):
        os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "1")
    # Build the JIT rasterizer before downloading the models.
    command(sys.executable, "-c", "import train")
    stamp.write_text(digest.hexdigest())
    if not training_only:
        os.environ["PYTHONPATH"] = str(SUBMODULES / "VGGT")
        command(sys.executable, "-c", "from preprocess.wan import WanRefiner; from vggt.models.vggt import VGGT")
    download_weights(training_only=training_only)
