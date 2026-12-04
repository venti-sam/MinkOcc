#!/usr/bin/env bash
# Build the minkocc image and (re)create the minkocc container from it.
#   docker/start.sh                                  build, then replace the container (does not ask)
#   NUSCENES_DIR=/path/to/nuscenes docker/start.sh   mount a nuScenes root (+ Occ3D gts/) at data/nuscenes
#   BASE=pytorch/pytorch:<tag> docker/start.sh       another PyTorch / CUDA base image
# The container idles (sleep infinity) with all GPUs, the host network and host IPC (DataLoader workers and DDP need
# the shared memory). Work happens in shells opened with docker/join.sh. Code, data/, work_dirs/ and wandb/ live in
# the bind-mounted repo; model downloads (Hugging Face, torchvision) in the volume minkocc-cache, which a rebuild
# keeps. Anything installed only inside the old container is lost. A failed build leaves the old container running.
set -euo pipefail

REPO=$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/.." && pwd)
NAME=${MINKOCC_CONTAINER:-minkocc}
IMAGE=${MINKOCC_IMAGE:-minkocc:latest}
CACHE_VOLUME=$NAME-cache
WORKDIR=/workspace/minkocc

case "${1:-}" in
    -h|--help) sed -n '2,10p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 0 ;;
esac

mounts=(-v "$REPO:$WORKDIR" -v "$CACHE_VOLUME:/home/minkocc/.cache" -v /etc/localtime:/etc/localtime:ro)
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

echo "Container $NAME is running from $IMAGE. Enter it with: docker/join.sh"
