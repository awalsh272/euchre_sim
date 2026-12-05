#!/bin/sh
# Start as root only long enough to hand the data volume (mounted root-owned) to the
# unprivileged app user, then run the server as that user.
set -e
if [ "$(id -u)" = "0" ]; then
    mkdir -p "${CARDSIM_STATE_DIR:-/data}"
    chown -R 1000:1000 "${CARDSIM_STATE_DIR:-/data}"
    # The invite file's folder stays root's: the app can read the invites but not change
    # them; `cardsim invite` (run as root over `fly ssh console`) edits them.
    if [ -n "${CARDSIM_INVITES_FILE:-}" ]; then
        dir=$(dirname "$CARDSIM_INVITES_FILE")
        mkdir -p "$dir"
        chown -R 0:1000 "$dir"
        chmod 750 "$dir"
        find "$dir" -type f -exec chmod 640 {} +
    fi
    exec setpriv --reuid=1000 --regid=1000 --init-groups "$@"
fi
exec "$@"
