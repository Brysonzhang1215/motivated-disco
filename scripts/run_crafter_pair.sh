#!/usr/bin/env bash
# Run on the assigned Runpod GPU. Completed discovery and transfer checkpoints resume.
set -euo pipefail
cd "$(dirname "$0")/.."
out="${1:-pilot}"
mkdir -p "$out"
exec 9>"$out/pair.lock"
flock -n 9
for stage in discovery baseline hybrid compare; do
    printf '%s %s\n' "$(date -u +%FT%TZ)" "$stage" >>"$out/stages.log"
    bash scripts/run_crafter_pilot.sh "$stage" --output "$out" >>"$out/$stage.log" 2>&1
done
