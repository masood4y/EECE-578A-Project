#!/usr/bin/env bash
# run.sh - build one tiled matmul kernel with MLIR, then check and time it.
#
# Usage:  scripts/run.sh M K N Mt Nt Kt
#   M K N     : matmul shape, C[MxN] += A[MxK] * B[KxN], in f32 elements
#   Mt Nt Kt  : tile sizes for the i, j, k loops (use 0 0 0 for untiled)
# Env vars:
#   CORE=n     core to pin to (default 0)
#   REPS=n     timed runs (default 20);  WARMUP=n  warm-up runs (default 5)
#   KEEP=1     keep the build directory for inspection
#
# Prints one CSV line: M,K,N,Mt,Nt,Kt,status,median_s,iqr_s,gflops,max_rel_err
set -euo pipefail

if [ $# -ne 6 ]; then
  echo "usage: $0 M K N Mt Nt Kt   (Mt Nt Kt = 0 0 0 for untiled)" >&2
  exit 2
fi
M=$1 K=$2 N=$3 MT=$4 NT=$5 KT=$6
CORE=${CORE:-0} REPS=${REPS:-20} WARMUP=${WARMUP:-5}

ROOT=$(cd "$(dirname "$0")/.." && pwd)
B="$ROOT/build/${M}x${K}x${N}_t${MT}x${NT}x${KT}"
mkdir -p "$B"

MLIR_OPT=${MLIR_OPT:-mlir-opt-19}
MLIR_TRANSLATE=${MLIR_TRANSLATE:-mlir-translate-19}
CLANG=${CLANG:-clang-19}

# ---- 1. Generate the kernel for this shape.
cat > "$B/mm.mlir" <<EOF
func.func @mm(%A: memref<${M}x${K}xf32>, %B: memref<${K}x${N}xf32>,
              %C: memref<${M}x${N}xf32>) attributes {llvm.emit_c_interface} {
  linalg.matmul ins(%A, %B : memref<${M}x${K}xf32>, memref<${K}x${N}xf32>)
                outs(%C : memref<${M}x${N}xf32>)
  return
}
EOF

# ---- 2. Tile it (skipped for 0 0 0).
if [ "$MT" = 0 ] && [ "$NT" = 0 ] && [ "$KT" = 0 ]; then
  cp "$B/mm.mlir" "$B/tiled.mlir"
else
  cat > "$B/tile.mlir" <<EOF
module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%root: !transform.any_op {transform.readonly}) {
    %mm = transform.structured.match ops{["linalg.matmul"]} in %root
          : (!transform.any_op) -> !transform.any_op
    %t, %l:3 = transform.structured.tile_using_for %mm tile_sizes [${MT}, ${NT}, ${KT}]
          : (!transform.any_op) -> (!transform.any_op, !transform.any_op, !transform.any_op, !transform.any_op)
    transform.yield
  }
}
EOF
  "$MLIR_OPT" "$B/mm.mlir" \
    --transform-preload-library="transform-library-paths=$B/tile.mlir" \
    --transform-interpreter -o "$B/tiled.mlir"
fi

# ---- 3. Lower to the LLVM dialect, translate to LLVM IR, compile.
"$MLIR_OPT" "$B/tiled.mlir" \
  --convert-linalg-to-loops \
  --expand-strided-metadata --lower-affine \
  --convert-scf-to-cf \
  --finalize-memref-to-llvm \
  --convert-arith-to-llvm --convert-cf-to-llvm \
  --convert-func-to-llvm \
  --reconcile-unrealized-casts -o "$B/lowered.mlir"

"$MLIR_TRANSLATE" --mlir-to-llvmir "$B/lowered.mlir" -o "$B/mm.ll"
"$CLANG" -O3 -march=native -c "$B/mm.ll" -o "$B/mm.o" 2>/dev/null

# ---- 4. Link with the harness and run it pinned to one core.
"$CLANG" -O3 -march=native "$ROOT/harness/harness.c" "$B/mm.o" -lm -o "$B/harness"

set +e
OUT=$(taskset -c "$CORE" "$B/harness" "$M" "$K" "$N" "$REPS" "$WARMUP")
RC=$?
set -e

# Insert the tile sizes after M,K,N so every CSV line is self-describing.
echo "$OUT" | awk -F, -v mt="$MT" -v nt="$NT" -v kt="$KT" \
  'BEGIN{OFS=","} {print $1,$2,$3,mt,nt,kt,$4,$5,$6,$7,$8}'

[ "${KEEP:-0}" = 1 ] || rm -rf "$B"
exit $RC
