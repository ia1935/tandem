#!/usr/bin/env bash
# Serialize GPU runs on the PC: bench/queue.sh <config.json> [label] ... (pairs). Detach with setsid nohup.
set -u
cd ~/inkling/engine
exec 9>~/inkling/runs/gpu.lock
flock 9
while [ $# -gt 0 ]; do
  cfg=$1; label=${2:-}; shift 2 || shift $#
  echo "== $(date +%T) $cfg $label"
  PATH=~/inkling/.venv/bin:$PATH ~/inkling/.venv/bin/python -m bench.bench --config "$cfg" --label "$label" 2>&1 | grep -v frozen | tail -3
done
