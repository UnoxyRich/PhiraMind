#!/bin/bash
# Open the private demo emulator. A double click needs no shell setup on this Mac.
set -euo pipefail
cd "$(dirname "$0")"
source scripts/mac_env.sh
echo 'PhiraMind will open a private Android emulator and play offline.'
echo 'The replay and input log will be saved under runs/. Press Control+C to stop.'
exec .venv/bin/python -u -m scripts.demo "$@"
