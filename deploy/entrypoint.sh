#!/bin/sh
# Start as root only long enough to hand the data volume (mounted root-owned) to the
# unprivileged app user, then run the server as that user.
set -e
if [ "$(id -u)" = "0" ]; then
    mkdir -p "${CARDSIM_STATE_DIR:-/data}"
    chown -R 1000:1000 "${CARDSIM_STATE_DIR:-/data}"
    exec setpriv --reuid=1000 --regid=1000 --init-groups "$@"
fi
exec "$@"
