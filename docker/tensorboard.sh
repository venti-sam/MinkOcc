#!/usr/bin/env bash
# Serve the TensorBoard logs of every run under work_dirs/ at http://localhost:6006 (the container shares the
# host's network; the port is not opened to other machines). Runs in the background in the minkocc container.
#   docker/tensorboard.sh [port]
set -euo pipefail

REPO=$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/.." && pwd)
default_name=minkocc
[ -f "$REPO/.git" ] && default_name=minkocc-$(basename "$REPO")   # a linked worktree, as in docker/start.sh
NAME=${MINKOCC_CONTAINER:-$default_name}
PORT=${1:-6006}
if docker exec "$NAME" pgrep -f "tensorboard.*--port $PORT" > /dev/null 2>&1; then
    echo "TensorBoard is already serving at http://localhost:$PORT"
    exit 0
fi
docker exec -d "$NAME" tensorboard --logdir work_dirs --port "$PORT" --host 127.0.0.1 --reload_interval 60
echo "TensorBoard: http://localhost:$PORT"
