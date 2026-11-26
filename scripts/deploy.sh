#!/usr/bin/env bash
# Sync the repo to the PC at ~/inkling/engine (code only).
set -euo pipefail
HOST="${INKLING_HOST:-<pc-ip>}"
cd "$(dirname "$0")/.."
ssh "$HOST" 'mkdir -p ~/inkling/engine ~/inkling/runs'
rsync -az --delete --exclude .git --exclude-from=.gitignore ./ "$HOST":inkling/engine/
ssh "$HOST" "echo $(git describe --always --dirty) > ~/inkling/engine/.deployed"
echo "deployed $(git rev-parse --short HEAD 2>/dev/null || echo uncommitted) -> $HOST:~/inkling/engine"
