#!/usr/bin/env bash
set -euo pipefail
source_dir="$(cd "$(dirname "$0")/.." && pwd)"
upstream="${1:-$source_dir/build/phira}"
revision=36d2669e2e3a2c17dba21bf7d1f868d00b1052ce
if [[ ! -d "$upstream/.git" ]]; then
  mkdir -p "$upstream"
  git -C "$upstream" init -q
  git -C "$upstream" remote add origin https://github.com/TeamFlos/phira.git
  git -C "$upstream" fetch --depth 1 origin "$revision"
  git -C "$upstream" checkout -q --detach FETCH_HEAD
fi
cd "$upstream"
[[ "$(git rev-parse HEAD)" = "$revision" ]] || { echo "Use the pinned Phira revision in a scratch checkout" >&2; exit 1; }
mkdir -p prpr/examples
cp "$source_dir/tools/motion.rs" prpr/examples/phiramind_motion.rs
CARGO_NET_GIT_FETCH_WITH_CLI=true cargo build --locked --release -p prpr --example phiramind_motion
echo "$PWD/target/release/examples/phiramind_motion"
