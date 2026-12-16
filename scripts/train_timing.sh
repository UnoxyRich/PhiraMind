#!/usr/bin/env bash
# Generate visual trajectories and fit a two-action policy. Never reads test charts.
set -euo pipefail
root=${1:-data}
network=${2:-runs/visual/playable/policy.onnx}
out=${3:-runs/stopping}
atlas=${4:-build/phira/assets/respack}
workers=${WORKERS:-6}
frames=${FRAMES:-300}
set --
if [[ "${DECORATIONS:-1}" = 1 ]]; then set -- --decorations; fi
mkdir -p "$out"
for split in val train; do
  python -u -m phiramind.episodes "$root" "$network" "$out/episodes" \
    --atlas "$atlas" --split "$split" --workers "$workers" --frames "$frames" "$@"
  python -u -m phiramind.rewards "$root" "$out/episodes/$split" "$out/$split.npz" --workers "$workers"
done
python -u -m phiramind.train_timing "$out/train.npz" "$out/val.npz" "$out"
