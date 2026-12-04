#!/usr/bin/env bash
# Stop the minkocc container (docker/join.sh starts it again; docker/start.sh recreates it).
# Stopping kills everything running in it, a training run for one. If ~/Projects/stop.sh exists, this hands over to
# it, which lists what is running and asks first (-y skips the question).
set -euo pipefail
NAME=${MINKOCC_CONTAINER:-minkocc}

if [ -x "$HOME/Projects/stop.sh" ]; then
    exec "$HOME/Projects/stop.sh" "$@" "$NAME"
fi
docker stop "$NAME" > /dev/null
echo "stopped $NAME"
