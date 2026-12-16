#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
source scripts/mac_env.sh
exec .venv/bin/python -u -m scripts.studio "$@"
