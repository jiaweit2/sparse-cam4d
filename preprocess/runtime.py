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
from utils.video_options import gpu_profile


ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / ".sparsecam4d"
ENV = RUNTIME / "video-env"
UV = RUNTIME / "bootstrap/bin/uv"
SUBMODULES = ROOT / "preprocess/submodules"
CAPTURE_SIZE = (1280, 720)
TRAIN_ITERATIONS = 30_000
# Only the native trainer's existing, precomputed legacy smoke fixtures use these.
CLIP_FRAMES = 17
SMOKE_STEPS = 4
VIDEO_DEPS = {"av": "15.1.0", "pillow": "11.2.1"}


def check_capture_size(capture, scene):
    if not isinstance(capture, dict) or capture.get("capture_size") != list(CAPTURE_SIZE):
        raise ValueError(f"Missing or incompatible capture size in {scene / 'capture.json'}; "
                         f"start a fresh {CAPTURE_SIZE[0]}x{CAPTURE_SIZE[1]} run in a new results directory "
                         "without --resume. Keep the old scene unchanged.")


def command(*args):
    subprocess.run(args, cwd=ROOT, check=True)


def ensure_python(check_input, *, module=None):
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
        gcc = int(subprocess.check_output(["gcc", "-dumpversion"]).split(b".")[0])
        if gcc not in range(9, 14) or (gpu_profile() == "dual-t4"
                                     and int(subprocess.check_output(["g++", "-dumpversion"]).split(b".")[0]) != gcc):
            raise RuntimeError("CUDA 12.4 needs a supported GCC/G++ pair (use Ubuntu GCC 11-13)")
        if " " in str(ROOT):
            raise ValueError("Clone into a path without spaces for the CUDA/Ninja build")
    if Path(sys.prefix) == ENV:
        if check_input:
            raise RuntimeError("Decoder environment incomplete. Re-run with system python3 to repair it.")
        command("nvidia-smi", "-L")
        return
    if not UV.exists():
        if gpu_profile() == "dual-t4":
            # Kaggle's notebook Python can lack venv/ensurepip. Bootstrap only
            # the private uv binary, never change the notebook's site packages.
            command(sys.executable, "-m", "pip", "install", "--no-deps", "--no-cache-dir",
                    "--target", UV.parents[1], "uv==0.8.22")
        else:
            command(sys.executable, "-m", "venv", UV.parents[1])
            command(UV.parent / "python", "-m", "pip", "install", "uv==0.8.22")
    python = ENV / "bin/python"
    if not python.exists():
        command(UV, "venv", "--python", "3.11.13", ENV)
    command(UV, "pip", "install", "--python", python, *(f"{k}=={v}" for k, v in VIDEO_DEPS.items()))
    os.environ.pop("PYTHONPATH", None)
    entry = ["-m", module] if module else [str(ROOT / "run.py")]
    os.execv(python, [str(python), *entry, *sys.argv[1:]])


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
    dual = gpu_profile() == "dual-t4"
    os.environ["TORCH_EXTENSIONS_DIR"] = str(RUNTIME / ("extensions-t4" if dual else "extensions"))
    if dual:
        os.environ["TORCH_CUDA_ARCH_LIST"] = "7.5"
    os.environ.setdefault("MAX_JOBS", "1")
    os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "1")
    command(target / "bin/nvcc", "--version")


def check_t4_pair():
    import torch

    if not torch.cuda.is_available() or torch.cuda.device_count() != 2:
        raise RuntimeError("dual-t4 requires exactly two visible Tesla T4 GPUs. Check CUDA_VISIBLE_DEVICES.")


def check_t4(device, role):
    import torch

    gpu = torch.cuda.get_device_properties(device)
    free, total = torch.cuda.mem_get_info(device)
    print(f"{role} on {device}: {gpu.name} SM {gpu.major}.{gpu.minor}, "
          f"{free // 2**20} MiB free of {total // 2**20} MiB", flush=True)
    if "T4" not in gpu.name.split() or (gpu.major, gpu.minor) != (7, 5) or total < 14 * 1024**3:
        raise RuntimeError(f"dual-t4 requires a T4 (SM 7.5) with at least 14 GiB total on {device}")
    if free < 13.5 * 1024**3:
        raise RuntimeError(f"dual-t4 needs 13.5 GiB free per GPU; free other workloads on {device}")


def preflight_cuda():
    import torch

    if gpu_profile() == "dual-t4":
        check_t4_pair()
        for rank in range(2):
            check_t4(torch.device("cuda", rank), "dual-t4 preflight")
        return
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA 12.4 / BF16 unavailable. Check the NVIDIA driver and CUDA_VISIBLE_DEVICES.")
    gpu = torch.cuda.get_device_properties(0)
    print(gpu)
    if gpu.total_memory < 23 * 1024**3:
        raise RuntimeError("This single-GPU training workflow requires a 24 GB GPU.")


def prepare_runtime(training_only=False, *, artifixer=False):
    if not training_only:
        command("git", "submodule", "update", "--init", "--checkout", "--", "preprocess/submodules/VGGT")
    lock = ROOT / "preprocess/video.lock"
    install = [UV, "pip", "install", "--python", sys.executable]
    if artifixer:
        from .artifixer_nf4 import BNB_VERSION

        command(*install, "-r", lock)
        command(*install, "--no-deps", f"bitsandbytes=={BNB_VERSION}")
    else:
        command(*install, "-r", lock.with_name("video-core.in"), "-c", lock)
    dual = gpu_profile() == "dual-t4"
    if dual:
        # Prefer the CUDA 12.4 wheel libraries over the notebook's host toolkit.
        nvidia = Path(sysconfig.get_path("purelib")) / "nvidia"
        libraries = [str(path) for path in sorted(nvidia.glob("*/lib"))]
        if os.environ.get("LD_LIBRARY_PATH"):
            libraries.append(os.environ["LD_LIBRARY_PATH"])
        os.environ["LD_LIBRARY_PATH"] = ":".join(libraries)
        if artifixer:
            os.environ["DIFFUSERS_ATTN_BACKEND"] = "native"
    os.environ["HF_ENABLE_PARALLEL_LOADING"] = "0"
    command(sys.executable, "-c", "from preprocess.runtime import preflight_cuda; preflight_cuda()")
    cuda_toolkit()
    native = ROOT / "simple-knn"
    digest = hashlib.sha256(lock.read_bytes())
    if dual:
        digest.update(b"sm_75")
    for path in sorted(native.iterdir()):
        if path.suffix in (".cu", ".h", ".cpp", ".py"):
            digest.update(path.read_bytes())
    stamp = ENV / ".native-build"
    if not stamp.exists() or stamp.read_text() != digest.hexdigest():
        command(*install, "--no-build-isolation", "--no-deps", "--reinstall", native)
    os.environ["SPARSECAM4D_MODEL_DIR"] = str(WEIGHTS)
    os.environ["TORCH_HOME"] = str(TORCH_HOME)
    # Build the JIT rasterizer before downloading the models.
    command(sys.executable, "-c", "import train")
    stamp.write_text(digest.hexdigest())
    if not training_only:
        os.environ["PYTHONPATH"] = str(SUBMODULES / "VGGT")
        command(sys.executable, "-c", "from vggt.models.vggt import VGGT")
        download_weights()
