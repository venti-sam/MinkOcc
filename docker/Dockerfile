# syntax=docker/dockerfile:1
#
# minkocc: long-lived dev/training container for MinkOcc-Zero. Built and run by docker/start.sh.
#   - PyTorch 2.7 with CUDA 12.8 (RTX 50xx / Blackwell needs CUDA >= 12.8), Python 3.11, from the pytorch/pytorch image.
#     Override with BASE=pytorch/pytorch:<tag> docker/start.sh.
#   - Runs as user `minkocc` with the host's UID/GID, so work_dirs/, targets and __pycache__ written into the
#     bind-mounted repo belong to you, not root.
#   - The image holds the dependencies (data, pseudo, logging and dev extras) and no copy of the code. minkocc is
#     installed editable at /workspace/minkocc, where docker/start.sh bind-mounts the repository: code changes need
#     no rebuild and the container cannot run an old copy. pyproject.toml changes need a rebuild.
#   - Without that mount `import minkocc` fails. With the code mounted at another path, set PYTHONPATH to it.
#   - No compiled extensions: the sparse convolutions are plain PyTorch.
ARG BASE=pytorch/pytorch:2.7.0-cuda12.8-cudnn9-runtime
FROM ${BASE}

LABEL org.opencontainers.image.title="minkocc" \
      org.opencontainers.image.description="MinkOcc-Zero dev/training environment: dependencies only, the code is bind-mounted" \
      org.opencontainers.image.source="https://github.com/venti-sam/MinkOcc"

ENV DEBIAN_FRONTEND=noninteractive
# libgl1/libglib2.0-0: nuscenes-devkit pulls in the non-headless opencv-python.
RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    less \
    libgl1 \
    libglib2.0-0 \
    tmux \
    && rm -rf /var/lib/apt/lists/*

# Remove whoever holds HOST_UID in the base image first.
ARG HOST_UID=1000
ARG HOST_GID=1000
RUN set -eux; \
    old=$(getent passwd "${HOST_UID}" | cut -d: -f1 || true); \
    if [ -n "$old" ]; then userdel -r "$old" || true; fi; \
    getent group "${HOST_GID}" > /dev/null || groupadd -g "${HOST_GID}" minkocc; \
    useradd -m -u "${HOST_UID}" -g "${HOST_GID}" -s /bin/bash minkocc; \
    mkdir -p /workspace/minkocc /home/minkocc/.cache; \
    chown -R "${HOST_UID}:${HOST_GID}" /workspace /home/minkocc

WORKDIR /workspace/minkocc
# Dependencies into the image's Python, keyed on pyproject.toml. The package is mounted for this step only: pip needs
# it to set up the editable install, and importing every module fails the build if a dependency or a subpackage is
# missing. The last line removes the empty mount point, which would otherwise import as an empty package.
COPY pyproject.toml README.md LICENSE ./
RUN --mount=type=bind,source=minkocc,target=/workspace/minkocc/minkocc \
    pip install --no-cache-dir -e ".[data,pseudo,logging,dev]" \
    && python -c "import importlib, pkgutil, minkocc, torch, nuscenes, transformers; \
mods = [importlib.import_module(m.name) for m in pkgutil.walk_packages(minkocc.__path__, 'minkocc.')]; \
print('minkocc', minkocc.__version__, '-', len(mods), 'modules import; torch', torch.__version__)"
RUN rm -rf /workspace/minkocc/minkocc /workspace/minkocc/*.egg-info

# NETRC: `wandb login` stores its key in the cache volume, so it survives a rebuild (start.sh also passes
# WANDB_API_KEY through from the host).
ENV PYTHONUNBUFFERED=1 \
    NETRC=/home/minkocc/.cache/netrc \
    HF_HOME=/home/minkocc/.cache/huggingface \
    TORCH_HOME=/home/minkocc/.cache/torch \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics

USER minkocc
CMD ["sleep", "infinity"]
