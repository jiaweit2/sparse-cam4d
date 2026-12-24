#!/usr/bin/env bash
# Standalone entry point: this file can be downloaded before Git is installed.
set -euo pipefail

stop() {
    echo "SparseCam4D stopped: $*" >&2
    exit 1
}

usage="Usage: bash launch.sh VIDEO_DIRECTORY [RESULTS_DIRECTORY] [--caption TEXT] [--baseline-m METERS] [--resume]"
[[ $# -ge 1 ]] || stop "$usage"
[[ -d $1 ]] || stop "Not a video directory: $1"
videos=$1
shift
results=${HOME}/4DGS-results
if [[ $# -gt 0 && $1 != --* ]]; then
    results=$1
    shift
fi
check_options() {
    while (( $# )); do
        case "$1" in
            --resume) shift ;;
            --caption|--baseline-m) (( $# >= 2 )) || stop "$usage"; shift 2 ;;
            *) stop "$usage" ;;
        esac
    done
}
check_options "$@"
[[ $(uname -sm) == "Linux x86_64" ]] || stop "Training requires x86-64 Ubuntu with an NVIDIA GPU."

# Prefer distro tools over an activated provider environment. Keep the driver on PATH.
export PATH="/usr/bin:/bin:/usr/sbin:/sbin:$PATH"
unset PYTHONHOME PYTHONPATH VIRTUAL_ENV CONDA_PREFIX CC CXX GIT_DIR GIT_WORK_TREE GIT_INDEX_FILE
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
input=$(realpath "$videos")
home=$(realpath "$HOME")
repo="$home/.sparsecam4d-launcher-real"
url=https://github.com/jiaweit2/sparse-cam4d.git
command -v nvidia-smi >/dev/null && nvidia-smi -L | grep -q '^GPU ' ||
    stop "No NVIDIA GPU visible to nvidia-smi. Check the host driver and GPU access (CUDA 12.4)."

command -v dpkg-query >/dev/null || stop "Expected Ubuntu with dpkg-query."
missing=()
for pkg in git python3 python3-venv build-essential ca-certificates; do
    if [[ $(dpkg-query -W -f='${db:Status-Status}' "$pkg" 2>/dev/null) != installed ]]; then
        missing+=("$pkg")
    fi
done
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

check_workflow() {
    [[ -f $1/run.py && -f $1/download_models.py && -f $1/preprocess/video-core.in && -f $1/preprocess/novel_views.py ]] ||
        stop "Missing the ArtiFixer-first video workflow in $1. Use a compatible checkout."
}

# A checked-out launcher must run its own revision, not fetch different code from main.
here=$(dirname "$(realpath "${BASH_SOURCE[0]}")")
if [[ -e $here/.git && $(basename "${BASH_SOURCE[0]}") == launch.sh ]]; then
    check_workflow "$here"
    exec 9< "$here"
    flock -n 9 || stop "Unable to lock $here. Check for another active launcher."
    exec /usr/bin/python3 "$here/run.py" "$input" --batch --output "$results" "$@"
fi

[[ $repo != *" "* ]] || stop "The CUDA build requires a home directory without spaces."
[[ $input != / && $repo/ != "$input/"* && $input/ != "$repo/"* ]] || stop "Keep videos separate from $repo."
[[ ! -L $repo ]] || stop "Refusing a symlink at $repo."
fresh=false
if [[ ! -e $repo ]]; then
    git clone --single-branch --branch main "$url" "$repo"
    git -C "$repo" config --local sparsecam4d.managed true
    fresh=true
fi

[[ -d $repo/.git && ! -L $repo/.git &&
   $(git -C "$repo" config --local --get sparsecam4d.managed) == true &&
   $(git -C "$repo" rev-parse --show-toplevel) == "$repo" &&
   $(git -C "$repo" config --local --get remote.origin.url) == "$url" &&
   $(git -C "$repo" symbolic-ref --short HEAD) == main ]] ||
    stop "Not a launcher-managed clone of the fork's main branch: $repo. Move it aside first."
# Hold the checkout stable until the last training process exits.
exec 9< "$repo"
flock -n 9 || stop "Unable to lock $repo. Check for another active launcher."
if [[ $fresh == false ]]; then
    changes=$(git -C "$repo" status --porcelain --untracked-files=normal --ignore-submodules=none)
    [[ -z $changes ]] || stop "Local changes in $repo; refusing to update or run it."
    git -C "$repo" fetch origin main
    git -C "$repo" merge-base --is-ancestor HEAD FETCH_HEAD ||
        stop "Local commits in $repo are not on the fork's main; refusing to overwrite them."
    git -C "$repo" merge --ff-only --no-overwrite-ignore FETCH_HEAD
fi

check_workflow "$repo"
exec /usr/bin/python3 "$repo/run.py" "$input" --batch --output "$results" "$@"
