#!/usr/bin/env bash
# run.sh - build one tiled matmul kernel with MLIR, then check and time it.
#
# Usage:  scripts/run.sh M K N Mt Nt Kt
#   M K N     : matmul shape, C[MxN] += A[MxK] * B[KxN], in f32 elements
#   Mt Nt Kt  : tile sizes for the i, j, k loops (use 0 0 0 for untiled)
# Env vars:
#   CORE=n     core to pin to (default 4)
#   REPS=n     timed runs (default 20);  WARMUP=n  warm-up runs (default 5)
#   KEEP=1     keep the build directory for inspection
#   ORDER=ikj  loop order inside each tile (default). ikj puts j innermost so
#              clang vectorizes without -ffast-math. ORDER=ijk keeps MLIR's
#              default order (k innermost: a reduction clang often won't vectorize).
#
# Prints one CSV line: M,K,N,Mt,Nt,Kt,status,median_s,iqr_s,gflops,max_rel_err,order
set -euo pipefail

if [ $# -ne 6 ]; then
  echo "usage: $0 M K N Mt Nt Kt   (Mt Nt Kt = 0 0 0 for untiled)" >&2
  exit 2
fi
M=$1 K=$2 N=$3 MT=$4 NT=$5 KT=$6
CORE=${CORE:-4} REPS=${REPS:-20} WARMUP=${WARMUP:-5} ORDER=${ORDER:-ikj}
case "$ORDER" in ikj|ijk) ;; *) echo "ORDER must be ikj or ijk" >&2; exit 2;; esac

ROOT=$(cd "$(dirname "$0")/.." && pwd)
B="$ROOT/build/${M}x${K}x${N}_t${MT}x${NT}x${KT}_${ORDER}"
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

# ---- 2. Transform: tile (unless 0 0 0), then set the loop order inside the tile.
UNTILED=0
if [ "$MT" = 0 ] && [ "$NT" = 0 ] && [ "$KT" = 0 ]; then UNTILED=1; fi

if [ "$UNTILED" = 1 ]; then
  TILE_OPS='    %t = transform.structured.match ops{["linalg.matmul"]} in %root
          : (!transform.any_op) -> !transform.any_op'
else
  TILE_OPS="    %mm = transform.structured.match ops{[\"linalg.matmul\"]} in %root
          : (!transform.any_op) -> !transform.any_op
    %t, %l:3 = transform.structured.tile_using_for %mm tile_sizes [${MT}, ${NT}, ${KT}]
          : (!transform.any_op) -> (!transform.any_op, !transform.any_op, !transform.any_op, !transform.any_op)"
fi

if [ "$ORDER" = ikj ]; then
  # generalize: linalg.matmul -> linalg.generic (interchange needs a generic op)
  # interchange [0, 2, 1]: iterators (i, j, k) become (i, k, j), so j is innermost
  ORDER_OPS='    %g = transform.structured.generalize %t : (!transform.any_op) -> !transform.any_op
    %o = transform.structured.interchange %g iterator_interchange = [0, 2, 1]
          : (!transform.any_op) -> !transform.any_op'
else
  ORDER_OPS=''
fi

if [ "$UNTILED" = 1 ] && [ "$ORDER" = ijk ]; then
  cp "$B/mm.mlir" "$B/tiled.mlir"
else
  {
    echo 'module attributes {transform.with_named_sequence} {'
    echo '  transform.named_sequence @__transform_main(%root: !transform.any_op {transform.readonly}) {'
    echo "$TILE_OPS"
    [ -n "$ORDER_OPS" ] && echo "$ORDER_OPS"
    echo '    transform.yield'
    echo '  }'
    echo '}'
  } > "$B/tile.mlir"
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

# Insert the tile sizes after M,K,N and the loop order at the end.
echo "$OUT" | awk -F, -v mt="$MT" -v nt="$NT" -v kt="$KT" -v ord="$ORDER" \
  'BEGIN{OFS=","} {print $1,$2,$3,mt,nt,kt,$4,$5,$6,$7,$8,ord}'

[ "${KEEP:-0}" = 1 ] || rm -rf "$B"
exit $RC
