#!/usr/bin/env bash
# build_pass.sh - configure and build tile-opt and model-check.
#
# Usage: scripts/build_pass.sh          (run from the repo root or anywhere)
# Output: pass/build/bin/tile-opt, pass/build/bin/model-check
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
MLIR_DIR=${MLIR_DIR:-/usr/lib/llvm-19/lib/cmake/mlir}

if [ ! -f "$MLIR_DIR/MLIRConfig.cmake" ]; then
  echo "error: no MLIRConfig.cmake in $MLIR_DIR (is libmlir-19-dev installed?)" >&2
  exit 1
fi

GEN=()
command -v ninja > /dev/null && GEN=(-G Ninja)

cmake -S "$ROOT/pass" -B "$ROOT/pass/build" "${GEN[@]}" \
  -DMLIR_DIR="$MLIR_DIR" \
  -DCMAKE_C_COMPILER=clang-19 -DCMAKE_CXX_COMPILER=clang++-19 \
  -DCMAKE_BUILD_TYPE=Release
cmake --build "$ROOT/pass/build" -j "$(nproc)"

echo
echo "Built:"
ls -l "$ROOT/pass/build/bin/tile-opt" "$ROOT/pass/build/bin/model-check"
