#!/bin/bash
# Run by the base image's /start.sh under `set -e`: a failure here would kill the pod, so no `set -e`.
set -uo pipefail

REPO_DIR=/workspace/assignment5-alignment
REPO_URL=${REPO_URL:-https://github.com/whong92/assignment5-alignment.git}

# Optional hands-off clone/pull with a read-only fine-grained GitHub token (Runpod secret).
# The token is passed per-command and never written to .git/config.
if [[ -n "${GITHUB_TOKEN:-}" ]]; then
    auth="AUTHORIZATION: basic $(printf 'x-access-token:%s' "$GITHUB_TOKEN" | base64 -w0)"
    if [[ ! -d "$REPO_DIR/.git" ]]; then
        git -c http.https://github.com/.extraheader="$auth" clone "$REPO_URL" "$REPO_DIR" \
            && git -C "$REPO_DIR" remote set-url --push origin git@github.com:whong92/assignment5-alignment.git
    else
        git -C "$REPO_DIR" -c http.https://github.com/.extraheader="$auth" pull --ff-only
    fi
fi

if [[ -f "$REPO_DIR/pyproject.toml" ]]; then
    uv pip install --no-deps -e "$REPO_DIR"
fi

# Optional: run a command on boot (e.g. "python -m cs336_alignment.train"), logging to /workspace/logs.
if [[ -n "${AUTORUN_CMD:-}" && -d "$REPO_DIR" ]]; then
    mkdir -p /workspace/logs
    (cd "$REPO_DIR" && nohup bash -lc "$AUTORUN_CMD" \
        > "/workspace/logs/autorun-$(date +%Y%m%d-%H%M%S).log" 2>&1 &)
fi

exit 0
