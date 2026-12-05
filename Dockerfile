# The euchre web app for friends: `cardsim play-web --public` (see README, "Sharing it
# with friends"). Secrets come from the host at run time, never from the image:
#   ANTHROPIC_API_KEY  key of a workspace with a monthly spend limit
#   CARDSIM_INVITES    name=token,name=token (make entries with `cardsim invite NAME`)
#   COACH_ENABLED      optional; "false" turns the coach off
FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PYTHONUNBUFFERED=1

WORKDIR /app

# Dependencies first (cached until uv.lock changes), then the project itself.
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --extra agent --no-install-project
COPY src ./src
COPY configs ./configs
RUN uv sync --frozen --no-dev --extra agent

# The server runs as an unprivileged user (uid 1000). The entrypoint starts as root only
# to give that user the /data volume, which keeps the coach's daily spending across
# restarts, then drops privileges.
RUN useradd --create-home --uid 1000 app && mkdir -p /data && chown app /data
COPY deploy/entrypoint.sh /usr/local/bin/entrypoint.sh

ENV PATH="/app/.venv/bin:$PATH" \
    CARDSIM_STATE_DIR=/data \
    NUMBA_CACHE_DIR=/tmp/numba-cache

EXPOSE 8080
ENTRYPOINT ["/usr/local/bin/entrypoint.sh"]
CMD ["cardsim", "play-web", "--public", "--host", "0.0.0.0", "--port", "8080", \
     "--results-dir", "/data/results"]
