#!/usr/bin/env bash
# Run the visual curriculum. A single temporary frame cache is reused between stages.
set -euo pipefail
root=${1:-data}
out=${2:-runs/visual}
atlas=${3:-build/phira/assets/respack}
workers=${WORKERS:-8}
manifest=${MANIFEST:-experiments/manifest.jsonl}
if [[ -e "$out" ]]; then
  echo "Choose a fresh output directory. Already exists: $out" >&2
  exit 1
fi
mkdir -p "$out"
cache=$(mktemp -d "$out/frames.XXXXXX")
stage() {
  local name=$1 visual_seed=$2 nval=$3 epochs=$4 lr=$5 train_seed=$6 init=$7
  shift 7
  if [[ "${SMOKE:-0}" = 1 ]]; then
    set -- "$@" --limit 3
    epochs=1
  fi
  for split in train val; do
    local count=96
    if [[ "$split" = val ]]; then count=$nval; fi
    python -u -m phiramind.samples "$root" --atlas "$atlas" --manifest "$manifest" \
      --dest "$cache" --split "$split" --count "$count" --seed "$visual_seed" \
      --workers "$workers" "$@"
  done
  python -m scripts.check_examples "$root" "$cache" "$out/$name/examples.json" \
    --atlas "$atlas" --manifest "$manifest" --seed "$visual_seed" --val-count "$nval" "$@"
  set --
  if [[ -n "$init" ]]; then set -- --init "$out/$init/best.pt"; fi
  python -u -m phiramind.train "$cache" "$out/$name" --batch 96 --epochs "$epochs" \
    --lr "$lr" --seed "$train_seed" "$@"
  python -m phiramind.evaluate "$out/$name/policy.onnx" "$cache/val" "$out/$name/val.json" \
    --thresholds .22 .32 .42 .48 .52 .60
}
stage base 905 56 12 .003 27 ''
stage feedback 1194 48 8 .0012 91 base --effects
stage texture 3364 48 6 .0008 143 feedback --effects --decorations
stage optics 5093 48 8 .0006 272 texture --effects --decorations --shaders
stage contrast 7781 48 6 .0004 481 optics --effects --decorations --shaders --fades
stage playable 9041 48 5 .000275 824 contrast --effects --decorations --shaders --fades --playable-only
# Delete only this invocation's scratch data after all stages completed.
rm -rf -- "$cache"
echo "Checkpoint saved to $out/playable/best.pt"
