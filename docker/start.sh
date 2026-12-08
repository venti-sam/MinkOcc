#!/usr/bin/env bash
# Build the minkocc image and (re)create the minkocc container from it.
#   docker/start.sh                                  build, then replace the container (does not ask)
#   NUSCENES_DIR=/path/to/nuscenes docker/start.sh   mount a nuScenes root (+ Occ3D gts/) at data/nuscenes
#   BASE=pytorch/pytorch:<tag> docker/start.sh       another PyTorch / CUDA base image
#   MINKOCC_CONTAINER=name docker/start.sh           another container name (join.sh and stop.sh read it too)
# The image holds the dependencies only; this repository is bind-mounted at /workspace/minkocc, so the container
# always runs the code that is on disk. It idles (sleep infinity) with all GPUs, the host network and host IPC
# (DataLoader workers and DDP need the shared memory). Work happens in shells opened with docker/join.sh. Code,
# data/, work_dirs/ and wandb/ live in the mounted repo; model downloads (Hugging Face, torchvision) in the volume
# minkocc-cache, which a rebuild keeps. Anything installed only inside the old container is lost. A failed build
# leaves the old container running.
# From a linked git worktree the container is named minkocc-<worktree folder>, so the main one is not replaced, and
# the main checkout's .git is mounted read-only so that git status, diff and log work inside (commit on the host).
set -euo pipefail

REPO=$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/.." && pwd)
IMAGE=${MINKOCC_IMAGE:-minkocc:latest}
CACHE_VOLUME=${MINKOCC_CACHE_VOLUME:-minkocc-cache}
WORKDIR=/workspace/minkocc

case "${1:-}" in
    -h|--help) sed -n '2,14p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 0 ;;
esac

# In a linked worktree .git is a file that points into the main checkout's .git directory.
default_name=minkocc
git_common=""
if [ -f "$REPO/.git" ]; then
    git_common=$(cd "$REPO" && readlink -f "$(git rev-parse --git-common-dir)")
    default_name=minkocc-$(basename "$REPO")
fi
NAME=${MINKOCC_CONTAINER:-$default_name}

mounts=(-v "$REPO:$WORKDIR" -v "$CACHE_VOLUME:/home/minkocc/.cache" -v /etc/localtime:/etc/localtime:ro)
if [ -n "$git_common" ]; then
    mounts+=(-v "$git_common:$git_common:ro")
fi
# Bulk data kept under ~/data and symlinked into the repo: mount it at the same path, or the symlinks dangle.
if [ -d "$HOME/data" ]; then
    mounts+=(-v "$HOME/data:$HOME/data")
fi
if [ -n "${NUSCENES_DIR:-}" ]; then
    if [ ! -d "$NUSCENES_DIR" ]; then
        echo "NUSCENES_DIR=$NUSCENES_DIR is not a directory." >&2
        exit 1
    fi
    if [ -L "$REPO/data" ]; then
        echo "$REPO/data is a symlink; put nuscenes under its target instead of setting NUSCENES_DIR." >&2
        exit 1
    fi
    mkdir -p "$REPO/data/nuscenes"   # as you, so Docker does not create it as root
    mounts+=(-v "$(readlink -f "$NUSCENES_DIR"):$WORKDIR/data/nuscenes")
fi

build_args=(--build-arg HOST_UID="$(id -u)" --build-arg HOST_GID="$(id -g)")
if [ -n "${BASE:-}" ]; then
    build_args+=(--build-arg BASE="$BASE")
fi
gpu=(--gpus all)
if docker info --format '{{range $k, $v := .Runtimes}}{{$k}} {{end}}' 2> /dev/null | grep -qw nvidia; then
    gpu=(--runtime=nvidia --gpus all)
fi

echo "Building $IMAGE from $REPO ..."
docker build --progress=plain --network host -f "$REPO/docker/Dockerfile" "${build_args[@]}" -t "$IMAGE" "$REPO"

# Only reached if the build succeeded.
docker rm -f "$NAME" > /dev/null 2>&1 || true
docker run -d --name "$NAME" \
    --init \
    "${gpu[@]}" \
    --ipc host \
    --network host \
    -e DISPLAY="${DISPLAY:-:0}" \
    -e WANDB_API_KEY \
    -v /tmp/.X11-unix:/tmp/.X11-unix \
    "${mounts[@]}" \
    -w "$WORKDIR" \
    "$IMAGE" > /dev/null

# The code comes from the mount, so this fails if the mount is wrong.
docker exec "$NAME" python -c "import minkocc; print('minkocc', minkocc.__version__, 'from', minkocc.__file__)"
if [ "$NAME" = minkocc ]; then
    echo "Container $NAME is running from $IMAGE. Enter it with: docker/join.sh"
else
    echo "Container $NAME is running from $IMAGE. Enter it with: MINKOCC_CONTAINER=$NAME docker/join.sh"
fi
