#!/usr/bin/env bash
# test_pass.sh - run the tile-opt regression tests in pass/test/.
#
#   select_tile_sizes.mlir  the pass records the expected tile on each matmul
#                           (expected values from scripts/model.py --picks)
#   skip.mlir               unsupported matmuls are skipped with a warning
#                           (both with and without apply=true)
#   apply.mlir              apply=true tiles each matmul with its pick
#
# Needs FileCheck: FileCheck-19 (package llvm-19-tools), or the Python port
# (pip install filecheck). Override with FILECHECK=/path/to/FileCheck.
set -uo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
TILE_OPT=${TILE_OPT:-$ROOT/pass/build/bin/tile-opt}
[ -x "$TILE_OPT" ] || { echo "error: $TILE_OPT not built; run scripts/build_pass.sh" >&2; exit 1; }

if [ -z "${FILECHECK:-}" ]; then
  for c in FileCheck-19 /usr/lib/llvm-19/bin/FileCheck FileCheck filecheck; do
    if command -v "$c" > /dev/null; then FILECHECK=$c; break; fi
  done
fi
[ -n "${FILECHECK:-}" ] || { echo "error: no FileCheck found (see the comment at the top)" >&2; exit 1; }

T="$ROOT/pass/test"
fail=0

if "$TILE_OPT" --select-tile-sizes "$T/select_tile_sizes.mlir" | "$FILECHECK" "$T/select_tile_sizes.mlir"; then
  echo "PASS  select_tile_sizes.mlir"
else
  echo "FAIL  select_tile_sizes.mlir"; fail=1
fi

if "$TILE_OPT" --select-tile-sizes -verify-diagnostics "$T/skip.mlir" > /dev/null; then
  echo "PASS  skip.mlir"
else
  echo "FAIL  skip.mlir"; fail=1
fi

if "$TILE_OPT" --select-tile-sizes=apply=true -verify-diagnostics "$T/skip.mlir" > /dev/null; then
  echo "PASS  skip.mlir (apply=true)"
else
  echo "FAIL  skip.mlir (apply=true)"; fail=1
fi

if "$TILE_OPT" --select-tile-sizes=apply=true "$T/apply.mlir" | "$FILECHECK" "$T/apply.mlir"; then
  echo "PASS  apply.mlir"
else
  echo "FAIL  apply.mlir"; fail=1
fi

exit $fail
