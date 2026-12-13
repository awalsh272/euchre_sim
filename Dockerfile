# The euchre web app for friends: `cardsim play-web --public` (see README, "Sharing it
# with friends"). Secrets come from the host at run time, never from the image:
#   ANTHROPIC_API_KEY  key of a workspace with a monthly spend limit
#   COACH_ENABLED      optional; "false" turns the coach off
#   LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY, LANGFUSE_BASE_URL (or LANGFUSE_HOST)
#                      optional; the coach then follows the Langfuse `production`
#                      label and traces go there (the CMD runs `--trace both`;
#                      without the keys only the JSONL files are written)
#   CARDSIM_TRACE_SALT optional; salt for hashed player ids (else /data/trace_salt)
#   AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY, AWS_ENDPOINT_URL_S3, AWS_REGION, BUCKET_NAME
#                      optional; set by `fly storage create`, for the hand-log backups
#                      that CARDSIM_SHIP_LOGS=1 turns on (docs/deploy.md)
# Invites are not a secret: they live in /data/access/invites.txt on the volume, edited
# on the machine with `cardsim invite NAME` (via `fly ssh console`), and the server
# re-reads the file when it changes.
FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PYTHONUNBUFFERED=1

WORKDIR /app

# Dependencies first (cached until uv.lock changes), then the project itself.
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --extra agent --extra trace --extra storage --no-install-project
COPY src ./src
COPY configs ./configs
RUN uv sync --frozen --no-dev --extra agent --extra trace --extra storage

# The server runs as an unprivileged user (uid 1000). The entrypoint starts as root only
# to give that user the /data volume, which keeps the coach's daily spending across
# restarts, then drops privileges.
RUN useradd --create-home --uid 1000 app && mkdir -p /data && chown app /data
COPY deploy/entrypoint.sh /usr/local/bin/entrypoint.sh

ENV PATH="/app/.venv/bin:$PATH" \
    CARDSIM_STATE_DIR=/data \
    CARDSIM_INVITES_FILE=/data/access/invites.txt \
    NUMBA_CACHE_DIR=/tmp/numba-cache

# The commit the image was built from, for the hand log's records (the image has no .git;
# the Deploy Action passes --build-arg GIT_SHA=<commit>). Last, so it busts no cache.
ARG GIT_SHA=""
ENV CARDSIM_GIT_SHA=$GIT_SHA

EXPOSE 8080
ENTRYPOINT ["/usr/local/bin/entrypoint.sh"]
CMD ["cardsim", "play-web", "--public", "--host", "0.0.0.0", "--port", "8080", \
     "--results-dir", "/data/results", "--trace", "both", "--hand-log"]
