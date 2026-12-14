#!/usr/bin/env bash
# Train in the minkocc container, detached in a tmux session that outlives this shell. A run whose work_dir
# already has latest.pth continues from it (--resume auto), in the same W&B run.
#   docker/train.sh configs/minkocc_zero.yaml [key=value ...]
#   docker exec -it <container> tmux attach -t <session>    watch it (detach again with Ctrl-b d)
# The console output also goes to work_dirs/console/<session>.log. Numbers and pictures: docker/tensorboard.sh,
# and the W&B project of train.tracking.wandb_project (docs/training.md, "Tracking").
set -euo pipefail

REPO=$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/.." && pwd)
case "${1:-}" in
    ""|-h|--help) sed -n '2,7p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 0 ;;
esac
default_name=minkocc
[ -f "$REPO/.git" ] && default_name=minkocc-$(basename "$REPO")   # a linked worktree, as in docker/start.sh
NAME=${MINKOCC_CONTAINER:-$default_name}
if [ "$(docker inspect -f '{{.State.Status}}' "$NAME" 2> /dev/null)" != running ]; then
    echo "Container '$NAME' is not running. Create it with docker/start.sh." >&2
    exit 1
fi

config=$1
shift
session=${MINKOCC_SESSION:-train-$(basename "${config%.yaml}")}   # set it for a second run of one config
if docker exec "$NAME" tmux has-session -t "$session" 2> /dev/null; then
    echo "A session '$session' is already running. Attach: docker exec -it $NAME tmux attach -t $session" >&2
    exit 1
fi
mkdir -p "$REPO/work_dirs/console"
logfile=work_dirs/console/$session.log
args=$(printf '%q ' "$config" "$@" --resume auto)
inner="minkocc-train $args 2>&1 | tee -a $logfile; echo \"training exited with status \${PIPESTATUS[0]}\" | tee -a $logfile"
docker exec "$NAME" tmux new-session -d -s "$session" "bash -c $(printf '%q' "$inner")"
echo "Started '$session' in $NAME."
echo "  watch:  docker exec -it $NAME tmux attach -t $session"
echo "  log:    $logfile (ends with 'training exited with status N')"
echo "  charts: docker/tensorboard.sh, then http://localhost:6006"
