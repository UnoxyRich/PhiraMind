#!/usr/bin/env bash
# Combine a locked rendered curriculum with aligned recordings, then fit both timing policies.
set -euo pipefail
if [[ $# -lt 4 ]]; then
  echo "Usage: bash scripts/train_transfer.sh DATA OUT TRAIN_CAPTURES VAL_CAPTURES [MORE_VAL_CAPTURES ...]" >&2
  exit 2
fi
data=$1
out=$2
train=$3
shift 3
workers=${WORKERS:-6}
atlas=${ATLAS:-build/phira/assets/respack}
init=${INIT:-experiments/visual/playable.pt}
experience=$data/experience
rendered=$data/playable
vision=$out/policy.onnx
if [[ -e "$out" ]]; then
  echo "Choose a fresh run directory. Already exists: $out" >&2
  exit 1
fi
mkdir -p "$out"
effects=(--effects --decorations --shaders --fades --playable-only)
for split in train val; do
  if [[ ! -e "$rendered/$split/complete" ]]; then
    count=96
    if [[ "$split" = val ]]; then count=48; fi
    python -u -m phiramind.samples "$data" --manifest experiments/manifest.jsonl \
      --dest "$rendered" --atlas "$atlas" --workers "$workers" --seed 9041 \
      --split "$split" --count "$count" "${effects[@]}"
  fi
  if [[ ! -e "$experience/$split/complete" ]]; then
    dirs=("$@")
    if [[ "$split" = train ]]; then dirs=("$train"); fi
    python -u -m scripts.prepare_experience "$data" "$experience" "${dirs[@]}" \
      --split "$split" --workers "$workers"
  fi
done
python -m scripts.check_examples "$data" "$rendered" "$out/rendered.json" \
  --atlas "$atlas" --seed 9041 "${effects[@]}"
cmp experiments/visual/playable-examples.json "$out/rendered.json"
python -m scripts.check_transfer "$data" "$out" "$train" "$@"
python -u -m phiramind.train "$rendered" "$out" --experience "$experience" \
  --init "$init" --epochs 3 --lr .00016 --batch 96 --seed 317
for set_name in experience playable optics texture; do
  if [[ -f "$data/$set_name/val/complete" ]]; then
    python -u -m phiramind.evaluate "$vision" "$data/$set_name/val" \
      "$out/$set_name-val.json" --thresholds .22 .30 .32 .42 .48 .52 .60
  fi
done
WORKERS="$workers" bash scripts/train_timing.sh "$data" "$vision" "$out/rendered-q" "$atlas"
for split in val train; do
  dirs=("$@")
  if [[ "$split" = train ]]; then dirs=("$train"); fi
  python -u -m scripts.observed_timing "$data" "$experience" "$vision" "$out/mixed-q" \
    "${dirs[@]}" --split "$split" --workers "$workers" --rendered "$out/rendered-q/$split.npz"
done
python -u -m phiramind.train_timing "$out/mixed-q/train.npz" "$out/mixed-q/val.npz" "$out/mixed-q"
