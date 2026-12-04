# syntax=docker/dockerfile:1
#
# minkocc: long-lived dev/training container. Built and run by docker/start.sh.
#   - PyTorch 2.7 with CUDA 12.8 (RTX 50xx / Blackwell needs CUDA >= 12.8), Python 3.11, from the pytorch/pytorch image.
#     Override with BASE=pytorch/pytorch:<tag> docker/start.sh.
#   - Runs as user `minkocc` with the host's UID/GID, so work_dirs/, targets and __pycache__ written into the
#     bind-mounted repo belong to you, not root.
#   - minkocc is installed editable from /workspace/minkocc with the data, pseudo, logging and dev extras. The run-time
#     bind mount supplies the code, so code changes need no rebuild; pyproject.toml changes do.
#   - No compiled extensions: the sparse convolutions are plain PyTorch.
ARG BASE=pytorch/pytorch:2.7.0-cuda12.8-cudnn9-runtime
FROM ${BASE}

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
# Dependencies into the image's Python, keyed on pyproject.toml. The editable install points at
# /workspace/minkocc/minkocc, which the bind mount replaces at run time.
COPY pyproject.toml README.md LICENSE ./
COPY minkocc ./minkocc
RUN pip install --no-cache-dir -e ".[data,pseudo,logging,dev]" \
    && python -c "import minkocc, torch, torchvision, nuscenes, transformers; print('torch', torch.__version__)"

ENV PYTHONUNBUFFERED=1 \
    HF_HOME=/home/minkocc/.cache/huggingface \
    TORCH_HOME=/home/minkocc/.cache/torch \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics

USER minkocc
CMD ["sleep", "infinity"]
