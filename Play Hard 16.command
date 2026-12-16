#!/bin/bash
# A dedicated profile keeps the original player and its archived sessions available.
set -euo pipefail
cd "$(dirname "$0")"
if [[ $# -eq 0 ]]; then
  set -- --chart-id 72828
fi
exec bash "Play PhiraMind.command" --model phiramind/models/hard16.onnx \
  --hands --anatomical --linked-fingers --anticipate --smooth-landings \
  --fingers 8 --width-mm 210 --reach-limit 3.8 --fixed --threshold .42 \
  --lead-ms 40 --repeat-ms 79 --drag-confidence .68 "$@"
