#!/usr/bin/env bash
# Open a shell in the minkocc container, starting it if it is stopped (create it first with docker/start.sh).
#   docker/join.sh [-r]   -r: as root
# If ~/Projects/join.sh exists, this hands over to it (shell kept in a tmux session, plus its -w and -d options).
set -euo pipefail
NAME=${MINKOCC_CONTAINER:-minkocc}

if [ -x "$HOME/Projects/join.sh" ]; then
    exec "$HOME/Projects/join.sh" "$@" "$NAME"
fi

user=()
while getopts "rh" opt; do
    case $opt in
        r) user=(-u root) ;;
        h) sed -n '2,4p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) exit 2 ;;
    esac
done

if ! docker inspect "$NAME" > /dev/null 2>&1; then
    echo "No container '$NAME'. Create it with docker/start.sh." >&2
    exit 1
fi
if [ "$(docker inspect -f '{{.State.Status}}' "$NAME")" != running ]; then
    echo "Starting $NAME ..."
    docker start "$NAME" > /dev/null
fi
exec docker exec -it "${user[@]}" -e DISPLAY="${DISPLAY:-:0}" "$NAME" bash
