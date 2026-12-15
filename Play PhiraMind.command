#!/bin/bash
# Open the private demo emulator. A double click needs no shell setup on this Mac.
set -euo pipefail
cd "$(dirname "$0")"
export PATH="/opt/homebrew/bin:/usr/local/bin:${ANDROID_HOME:-$HOME/Library/Android/sdk}/platform-tools:$PATH"
if [[ ! -x .venv/bin/python ]]; then
  if command -v uv >/dev/null; then
    uv venv --python 3.11 .venv
  else
    python3 -c 'import sys; sys.exit("Python 3.11+ or uv required") if sys.version_info < (3, 11) else None'
    python3 -m venv .venv
  fi
fi
if ! .venv/bin/python -c 'import av, onnxruntime, requests, yaml, cv2, PIL, numpy' 2>/dev/null; then
  if command -v uv >/dev/null; then
    uv pip install --python .venv/bin/python -e .
  else
    .venv/bin/python -m pip install -e .
  fi
fi
echo 'PhiraMind will open a private Android emulator and play offline.'
echo 'The replay and input log will be saved under runs/. Press Control+C to stop.'
exec .venv/bin/python -u -m scripts.demo "$@"
