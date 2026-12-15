#!/usr/bin/env bash
# Standalone entry point: this file can be downloaded before Git is installed.
set -euo pipefail

stop() {
    echo "SparseCam4D stopped: $*" >&2
    exit 1
}

usage="Usage: bash launch.sh VIDEO_DIRECTORY [RESULTS_DIRECTORY] [--resume] | --kaggle [--restore SCENE_DIRECTORY]"
[[ $# -ge 1 ]] || stop "$usage"
[[ $(uname -sm) == "Linux x86_64" ]] || stop "Training requires x86-64 Ubuntu with an NVIDIA GPU."
kaggle=false
if [[ $1 == --kaggle ]]; then
    kaggle=true
    shift
    [[ $# == 0 || ( $# == 2 && $1 == --restore ) ]] || stop "$usage"
    python=$(command -v python3) || stop "Expected Kaggle's Python 3 on PATH."
    repo=/kaggle/temp/sparsecam4d-t4
    [[ -d /kaggle/working ]] || stop "Use --kaggle inside a Kaggle Notebook."
    mkdir -p /kaggle/temp
    export SPARSECAM4D_MODEL_DIR=/kaggle/temp/sparsecam4d-models
    export TMPDIR=/kaggle/temp XDG_CACHE_HOME=/kaggle/temp/cache
    export UV_CACHE_DIR=/kaggle/temp/cache/uv UV_PYTHON_INSTALL_DIR=/kaggle/temp/python
    export MAX_JOBS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
    unset UV_SYSTEM_PYTHON UV_PYTHON UV_PROJECT_ENVIRONMENT PIP_TARGET PIP_PREFIX
else
    [[ -d $1 ]] || stop "Not a video directory: $1"
    input=$(realpath "$1")
    shift
    results=${HOME}/4DGS-results-t4
    if [[ $# -gt 0 && $1 != --* ]]; then
        results=$1
        shift
    fi
    [[ $# == 0 || ( $# == 1 && $1 == --resume ) ]] || stop "$usage"
    repo="$(realpath "$HOME")/.sparsecam4d-launcher-t4"
fi

# Prefer distro tools over an activated provider environment. Keep the driver on PATH.
export PATH="/usr/bin:/bin:/usr/sbin:/sbin:$PATH:/usr/local/nvidia/bin"
for driver in /usr/local/nvidia/lib64 /usr/lib64-nvidia; do
    if [[ -d $driver ]]; then
        export LD_LIBRARY_PATH="$driver${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    fi
done
unset PYTHONHOME PYTHONPATH VIRTUAL_ENV CONDA_PREFIX CC CXX GIT_DIR GIT_WORK_TREE GIT_INDEX_FILE
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
branch=dual-t4
legacy_branch=jiaweit2-sparsecam4d-t4
url=https://github.com/jiaweit2/sparse-cam4d.git
command -v nvidia-smi >/dev/null && nvidia-smi -L | grep -q '^GPU ' ||
    stop "No NVIDIA GPU visible to nvidia-smi. Check the host driver and GPU access (CUDA 12.4)."

missing=()
if [[ $kaggle == true ]]; then
    for tool in git gcc g++ flock; do
        command -v "$tool" >/dev/null || stop "Missing $tool in the Kaggle image."
    done
else
    command -v dpkg-query >/dev/null || stop "Expected Ubuntu with dpkg-query."
    for pkg in git python3 python3-venv build-essential ca-certificates; do
        if [[ $(dpkg-query -W -f='${db:Status-Status}' "$pkg" 2>/dev/null) != installed ]]; then
            missing+=("$pkg")
        fi
    done
fi
if (( ${#missing[@]} )); then
    command -v apt-get >/dev/null || stop "Missing ${missing[*]}; apt-get is unavailable."
    apt=(apt-get)
    if (( EUID != 0 )); then
        command -v sudo >/dev/null || stop "Need root or sudo to install: ${missing[*]}"
        apt=(sudo apt-get)
    fi
    echo "Installing missing Ubuntu packages: ${missing[*]}"
    "${apt[@]}" update && "${apt[@]}" install -y --no-install-recommends --no-remove "${missing[@]}" ||
        stop "Could not install ${missing[*]}. Check apt sources and root/sudo access."
fi

# A checked-out launcher must run its own revision, not fetch different code from main.
here=$(dirname "$(realpath "${BASH_SOURCE[0]}")")
if [[ $kaggle == false && -e $here/.git && $(basename "${BASH_SOURCE[0]}") == launch.sh ]]; then
    [[ $(git -C "$here" symbolic-ref --short HEAD) == "$branch" ]] ||
        stop "Run this launcher from a dedicated $branch checkout, not $here."
    [[ -f $here/run.py && -f $here/preprocess/wan.py && -f $here/download_models.py ]] ||
        stop "Incomplete Wan2.2 5B + LoRA checkout at $here."
    exec 9< "$here"
    flock -n 9 || stop "Unable to lock $here. Check for another active launcher."
    exec /usr/bin/python3 "$here/run.py" "$input" --batch --output "$results" "$@"
fi

[[ $repo != *" "* ]] || stop "The CUDA build requires a home directory without spaces."
[[ $kaggle == true || ( $input != / && $repo/ != "$input/"* && $input/ != "$repo/"* ) ]] ||
    stop "Keep videos separate from $repo."
[[ ! -L $repo ]] || stop "Refusing a symlink at $repo."
fresh=false
if [[ ! -e $repo ]]; then
    git clone --single-branch --branch "$branch" "$url" "$repo"
    git -C "$repo" config --local sparsecam4d.managed true
    fresh=true
fi

[[ -d $repo/.git && ! -L $repo/.git ]] || stop "Not a launcher-managed clone: $repo."
# Lock before inspecting or migrating an existing checkout, through training.
exec 9< "$repo"
flock -n 9 || stop "Unable to lock $repo. Check for another active launcher."
current=$(git -C "$repo" branch --show-current)
[[ $(git -C "$repo" config --local --get sparsecam4d.managed) == true &&
   $(git -C "$repo" rev-parse --show-toplevel) == "$repo" &&
   $(git -C "$repo" config --local --get-all remote.origin.url) == "$url" &&
   ( $current == "$branch" || $current == "$legacy_branch" ) ]] ||
    stop "Not a launcher-managed clone of the fork's $branch branch: $repo. Move it aside first."
if [[ $fresh == false ]]; then
    changes=$(git -C "$repo" status --porcelain --untracked-files=normal --ignore-submodules=none)
    [[ -z $changes ]] || stop "Local changes in $repo; refusing to update or run it."
    # Old --single-branch clones only fetch the retired name. Fetch the new
    # ref explicitly and prove ancestry before changing any local branch.
    fetch=$(git -C "$repo" config --local --get-all remote.origin.fetch)
    refspec="refs/heads/$branch:refs/remotes/origin/$branch"
    [[ $fetch == "+$refspec" || $fetch == "+refs/heads/$legacy_branch:refs/remotes/origin/$legacy_branch" ]] ||
        stop "Unexpected origin fetch configuration in $repo; refusing to replace it."
    git -C "$repo" fetch --no-tags origin "$refspec"
    git -C "$repo" merge-base --is-ancestor HEAD "refs/remotes/origin/$branch" ||
        stop "Local commits in $repo are not on the fork's $branch; refusing to overwrite them."
    if [[ $current == "$legacy_branch" ]]; then
        git -C "$repo" switch --no-track -c "$branch"
    fi
    if [[ $fetch != "+$refspec" ]]; then
        git -C "$repo" remote set-branches origin "$branch"
    fi
    if [[ $(git -C "$repo" for-each-ref --format='%(upstream)' "refs/heads/$branch") != "refs/remotes/origin/$branch" ]]; then
        git -C "$repo" branch --set-upstream-to="origin/$branch" "$branch"
    fi
    git -C "$repo" merge --ff-only --no-overwrite-ignore "refs/remotes/origin/$branch"
fi

[[ -f $repo/preprocess/wan.py && -f $repo/download_models.py ]] ||
    stop "The managed clone does not contain the Wan2.2 5B + LoRA workflow."
if [[ $kaggle == true ]]; then
    cd "$repo"
    # Keep notebook site packages out of the stdlib-only bootstrap.
    exec "$python" -S kaggle_t4.py "$@"
fi
exec /usr/bin/python3 "$repo/run.py" "$input" --batch --output "$results" "$@"
