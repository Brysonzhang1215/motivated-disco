#!/usr/bin/env bash
# Sequential execution keeps discovery and fresh-agent training on the same GPU.
# Set CRAFTER_ARCHIVE_QUEUE on a space-constrained worker. Completed agents
# can train in sequence while their archives wait for the download client.
set -euo pipefail
cd "$(dirname "$0")/.."
budget=${1:?common fresh-agent action budget}
output=${2:?output directory}
hybrid=${3:?completed hybrid discovery directory}
external=${4:?completed native-reward discovery directory}
mkdir -p "$output"
exec 9>"$output/experiment.lock"
flock -n 9
trap 'echo "$?" > "$output/exit-code"' EXIT
args=(--budget "$budget" --output "$output" --hybrid-discovery "$hybrid" --external-discovery "$external")
for seed in 0 1 2; do
    for arm in baseline further hybrid; do
        echo "$arm $seed" > "$output/current-stage"
        folder="$output/$arm/seed-$seed"
        mkdir -p "$folder"
        if [ -f "$folder/result.json.gz" ] && [ ! -f "$folder/result.json" ]; then
            gzip -dc "$folder/result.json.gz" > "$folder/result.json.part"
            mv -f "$folder/result.json.part" "$folder/result.json"
        fi
        bash scripts/run_crafter_pilot.sh controlled train "${args[@]}" --arm "$arm" --seed "$seed" >>"$folder/train.log" 2>&1
        if [ -n "${CRAFTER_ARCHIVE_QUEUE:-}" ]; then
            queue=$CRAFTER_ARCHIVE_QUEUE
            mkdir -p "$queue"
            name="$arm-seed-$seed"
            if [ ! -f "$queue/$name.verified" ] && [ ! -s "$queue/$name.sha256" ]; then
                tar -C "$output" -czf "$queue/$name.partial" "$arm/seed-$seed"
                mv "$queue/$name.partial" "$queue/$name.tgz"
                sha256sum "$queue/$name.tgz" | cut -d' ' -f1 > "$queue/$name.digest.part"
                mv "$queue/$name.digest.part" "$queue/$name.sha256"
            fi
            # Preserve all scientific results on the network volume. The larger
            # restart state stays on this worker until the Mac verifies its copy.
            if [ ! -f "$folder/result.json.gz" ]; then
                gzip -c "$folder/result.json" > "$folder/result.json.gz.part"
                gzip -t "$folder/result.json.gz.part"
                mv "$folder/result.json.gz.part" "$folder/result.json.gz"
            fi
            for file in training.pkl result.json; do
                if [ ! -L "$folder/$file" ]; then
                    if [ -f "$folder/$file" ]; then
                        mv "$folder/$file" "$queue/$name-$file"
                    fi
                    test -s "$queue/$name-$file"
                    ln -s "$queue/$name-$file" "$folder/$file"
                fi
            done
        fi
    done
done
echo compare > "$output/current-stage"
bash scripts/run_crafter_pilot.sh controlled compare "${args[@]}" >>"$output/compare.log" 2>&1
