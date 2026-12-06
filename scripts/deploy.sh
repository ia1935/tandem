#!/usr/bin/env bash
# Sync the repo to the PC at ~/inkling/engine (code only).
# Set INKLING_HOST to the PC's ssh host (e.g. a Tailscale name or IP).
set -euo pipefail
HOST="${INKLING_HOST:?set INKLING_HOST to the ssh host of the PC}"
cd "$(dirname "$0")/.."
ssh "$HOST" 'mkdir -p ~/inkling/engine ~/inkling/runs'
rsync -az --delete --exclude .git --exclude-from=.gitignore ./ "$HOST":inkling/engine/
ssh "$HOST" "echo $(git describe --always --dirty) > ~/inkling/engine/.deployed"
echo "deployed $(git rev-parse --short HEAD 2>/dev/null || echo uncommitted) -> $HOST:~/inkling/engine"
