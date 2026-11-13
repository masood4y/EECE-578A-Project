#!/usr/bin/env bash
# run.sh - build one tiled matmul kernel with MLIR, then check and time it.
#
# Usage:  scripts/run.sh M K N Mt Nt Kt
#         scripts/run.sh M K N auto
#   M K N     : matmul shape, C[MxN] += A[MxK] * B[KxN], in f32 elements
#   Mt Nt Kt  : cache-tile sizes for the i, j, k loops (0 0 0 = no cache tile)
#   auto      : let the compiler choose: tile-opt --select-tile-sizes picks
#               and applies the cache tile, then the reg kernel is built as
#               usual. The CSV line reports the tile it chose; kernel = auto.
# Env vars:
#   KERNEL=reg  how the inside of each tile is compiled (default reg):
#               reg  fixed register tile (RM x RN x 1), vectorized, with C kept
#                    in registers across the k loop. Use this for experiments.
#               ikj  week-1 kernel: j innermost, left to clang to vectorize
#               ijk  MLIR's default order: k innermost (often not vectorized)
#   RM=8 RN=32  register-tile rows and columns (reg kernel only)
#   CORE=n      core to pin to (default 4)
#   REPS=n      timed runs (default 20);  WARMUP=n  warm-up runs (default 5)
#   KEEP=1      keep the build directory for inspection
#   FMA=0       separate multiply and add (default; faster here). FMA=1 fuses them
#   LLC=none    compile the kernel with clang alone instead of clang + llc
#   TILE_OPT=   path to tile-opt (default pass/build/bin/tile-opt)
#
# Prints one CSV line: M,K,N,Mt,Nt,Kt,status,median_s,iqr_s,gflops,max_rel_err,kernel
set -euo pipefail

die() { echo "run.sh: $*" >&2; exit 3; }

AUTO=0
if [ $# -eq 4 ] && [ "$4" = auto ]; then
  AUTO=1
  M=$1 K=$2 N=$3 MT=auto NT=auto KT=auto
elif [ $# -eq 6 ]; then
  M=$1 K=$2 N=$3 MT=$4 NT=$5 KT=$6
else
  echo "usage: $0 M K N Mt Nt Kt   (Mt Nt Kt = 0 0 0 for no cache tile)" >&2
  echo "       $0 M K N auto       (the compiler chooses the cache tile)" >&2
  exit 2
fi
CORE=${CORE:-4} REPS=${REPS:-20} WARMUP=${WARMUP:-5}
KERNEL=${KERNEL:-${ORDER:-reg}}          # ORDER= still works for ikj/ijk
RM=${RM:-8} RN=${RN:-32}
case "$KERNEL" in reg|ikj|ijk) ;; *) die "KERNEL must be reg, ikj or ijk";; esac
[ "$AUTO" = 0 ] || [ "$KERNEL" = reg ] || die "auto works with KERNEL=reg only"

UNTILED=0
if [ "$AUTO" = 0 ] && [ "$MT" = 0 ] && [ "$NT" = 0 ] && [ "$KT" = 0 ]; then UNTILED=1; fi

# ---- 0. Check sizes. Partial (leftover) tiles are not supported yet:
#         every tile must divide its dimension exactly.
if [ "$AUTO" = 0 ] && [ "$UNTILED" = 0 ]; then
  [ "$MT" -gt 0 ] && [ "$NT" -gt 0 ] && [ "$KT" -gt 0 ] || die "tile sizes must all be > 0 (or all 0)"
  [ "$MT" -le "$M" ] && [ "$NT" -le "$N" ] && [ "$KT" -le "$K" ] || die "tile larger than the matrix"
  [ $((M % MT)) = 0 ] && [ $((N % NT)) = 0 ] && [ $((K % KT)) = 0 ] \
    || die "tile ${MT}x${NT}x${KT} does not divide ${M}x${N}x${K} (partial tiles not supported yet)"
fi
if [ "$KERNEL" = reg ]; then
  [ $((M % RM)) = 0 ] && [ $((N % RN)) = 0 ] \
    || die "M must be a multiple of RM=$RM and N of RN=$RN for the reg kernel"
  if [ "$AUTO" = 0 ] && [ "$UNTILED" = 0 ]; then
    [ $((MT % RM)) = 0 ] && [ $((NT % RN)) = 0 ] \
      || die "Mt must be a multiple of RM=$RM and Nt of RN=$RN for the reg kernel"
  fi
fi

ROOT=$(cd "$(dirname "$0")/.." && pwd)
if [ "$AUTO" = 1 ]; then
  B="$ROOT/build/${M}x${K}x${N}_auto"
else
  B="$ROOT/build/${M}x${K}x${N}_t${MT}x${NT}x${KT}_${KERNEL}"
fi
mkdir -p "$B"

MLIR_OPT=${MLIR_OPT:-mlir-opt-19}
MLIR_TRANSLATE=${MLIR_TRANSLATE:-mlir-translate-19}
CLANG=${CLANG:-clang-19}
TILE_OPT=${TILE_OPT:-$ROOT/pass/build/bin/tile-opt}

# ---- 1. Generate the kernel for this shape.
cat > "$B/mm.mlir" <<EOF
func.func @mm(%A: memref<${M}x${K}xf32>, %B: memref<${K}x${N}xf32>,
              %C: memref<${M}x${N}xf32>) attributes {llvm.emit_c_interface} {
  linalg.matmul ins(%A, %B : memref<${M}x${K}xf32>, memref<${K}x${N}xf32>)
                outs(%C : memref<${M}x${N}xf32>)
  return
}
EOF

SRC="$B/mm.mlir"

# ---- 1b. auto: the compiler pass chooses and applies the cache tile.
if [ "$AUTO" = 1 ]; then
  [ -x "$TILE_OPT" ] || die "$TILE_OPT not built; run scripts/build_pass.sh"
  "$TILE_OPT" "$B/mm.mlir" --select-tile-sizes='apply=true remarks=true' \
    --mlir-print-op-on-diagnostic=false -o "$B/cached.mlir" 2> "$B/select.log" \
    || { cat "$B/select.log" >&2; die "tile-opt failed"; }
  PICK=$(grep -o 'tile [0-9]*x[0-9]*x[0-9]*' "$B/select.log" | head -1 | cut -d' ' -f2 || true)
  [ -n "$PICK" ] || { cat "$B/select.log" >&2; die "tile-opt chose no tile for ${M}x${K}x${N}"; }
  IFS=x read -r MT NT KT <<< "$PICK"
  SRC="$B/cached.mlir"
  UNTILED=1          # cache tiling is done; the script below adds only the register tile
fi

# ---- 2. Write the transform script.
T='!transform.any_op'
{
  echo 'module attributes {transform.with_named_sequence} {'
  echo "  transform.named_sequence @__transform_main(%root: $T {transform.readonly}) {"
  echo "    %mm = transform.structured.match ops{[\"linalg.matmul\"]} in %root : ($T) -> $T"

  # 2a. Cache tile (the decision the model makes).
  if [ "$UNTILED" = 1 ]; then
    echo "    %ct = transform.structured.match ops{[\"linalg.matmul\"]} in %root : ($T) -> $T"
  else
    echo "    %ct, %cl:3 = transform.structured.tile_using_for %mm tile_sizes [${MT}, ${NT}, ${KT}]"
    echo "          : ($T) -> ($T, $T, $T, $T)"
  fi

  case "$KERNEL" in
  reg)
    # 2b. Register tile: RM rows x RN columns of C, one k step at a time.
    #     Loops come out as i, j, k (k innermost), so C[i:i+RM, j:j+RN] is
    #     the same block for every k step and can stay in registers.
    echo "    %rt, %rl:3 = transform.structured.tile_using_for %ct tile_sizes [${RM}, ${RN}, 1]"
    echo "          : ($T) -> ($T, $T, $T, $T)"
    # 2c. Turn the RMxRNx1 matmul into vector ops (vector.contract on
    #     vector<${RM}x${RN}xf32>).
    echo "    transform.structured.vectorize %rt : $T"
    echo "    %f = transform.structured.match ops{[\"func.func\"]} in %root : ($T) -> $T"
    # 2d. Move loop-invariant code (the C subview) out of the k loop, then
    #     hoist the C read/write out of it: C stays in registers across k.
    echo "    transform.apply_licm to %rl#2 : $T"
    echo "    %fh = transform.structured.hoist_redundant_vector_transfers %f : ($T) -> $T"
    # 2e. Lower vector.contract to outer products, then to per-row FMAs.
    echo "    transform.apply_patterns to %fh {"
    echo "      transform.apply_patterns.vector.lower_contraction lowering_strategy = \"outerproduct\""
    echo "      transform.apply_patterns.vector.lower_outerproduct"
    echo "      transform.apply_patterns.vector.transfer_permutation_patterns"
    echo "      transform.apply_patterns.vector.lower_broadcast"
    echo "      transform.apply_patterns.vector.lower_transpose"
    echo "      transform.apply_patterns.vector.lower_shape_cast"
    echo "      transform.apply_patterns.canonicalization"
    echo "    } : $T"
    ;;
  ikj)
    # Week-1 kernel: j innermost, no explicit vectorization.
    echo "    %g = transform.structured.generalize %ct : ($T) -> $T"
    echo "    %o = transform.structured.interchange %g iterator_interchange = [0, 2, 1] : ($T) -> $T"
    ;;
  ijk) ;;  # MLIR default order, nothing more to do.
  esac

  echo '    transform.yield'
  echo '  }'
  echo '}'
} > "$B/tile.mlir"

"$MLIR_OPT" "$SRC" \
  --transform-preload-library="transform-library-paths=$B/tile.mlir" \
  --transform-interpreter -o "$B/tiled.mlir"

# ---- 3. Lower to the LLVM dialect, translate to LLVM IR, compile.
#   convert-vector-to-scf full-unroll: split 2-D vector reads/writes into
#   1-D ones (one per row), which convert-vector-to-llvm can handle.
"$MLIR_OPT" "$B/tiled.mlir" \
  --canonicalize --cse \
  --convert-vector-to-scf="full-unroll=true" \
  --convert-linalg-to-loops \
  --expand-strided-metadata --lower-affine \
  --convert-scf-to-cf \
  --convert-vector-to-llvm \
  --finalize-memref-to-llvm \
  --convert-arith-to-llvm --convert-cf-to-llvm \
  --convert-func-to-llvm \
  --reconcile-unrealized-casts -o "$B/lowered.mlir"

"$MLIR_TRANSLATE" --mlir-to-llvmir "$B/lowered.mlir" -o "$B/mm.ll"
# Optimize the IR with clang, then generate machine code with llc.
# llc's --fp-contract controls whether multiply + add fuse into one FMA
# (clang ignores -ffp-contract for .ll input). PIC so it links into the harness.
#   FMA=0 (default) keep separate multiply and add: measured faster on Zen 5,
#   which runs adds and multiplies on separate pipes.  FMA=1 fuses into FMAs.
#   LLC=none  skip llc and compile with clang alone (never fuses).
LLC=${LLC:-llc-19} FMA=${FMA:-0}
if [ "$LLC" != none ] && command -v "$LLC" > /dev/null; then
  [ "$FMA" = 1 ] && CONTRACT=fast || CONTRACT=off
  "$CLANG" -O3 -march=native -S -emit-llvm "$B/mm.ll" -o "$B/mm.opt.ll" 2>/dev/null
  "$LLC" -O3 -mcpu=native --fp-contract=$CONTRACT --relocation-model=pic \
    -filetype=obj "$B/mm.opt.ll" -o "$B/mm.o"
else
  [ "$LLC" = none ] || echo "run.sh: warning: $LLC not found; compiling with clang alone" >&2
  FMA=0
  "$CLANG" -O3 -march=native -c "$B/mm.ll" -o "$B/mm.o" 2>/dev/null
fi

# Sanity check on the machine code: the reg kernel must use vector
# multiply or FMA instructions on ymm/zmm registers.
if [ "$KERNEL" = reg ]; then
  OBJDUMP=${OBJDUMP:-$(command -v llvm-objdump-19 || command -v objdump || true)}
  if [ -n "$OBJDUMP" ]; then
    "$OBJDUMP" -d --no-show-raw-insn "$B/mm.o" > "$B/mm.s" 2>/dev/null || true
    if ! grep -Eq 'v(fn?m(add|sub)[0-9]+ps|mulps)[[:space:]].*%?[yz]mm' "$B/mm.s"; then
      echo "run.sh: warning: no vector multiply/FMA instructions in $B/mm.o - not vectorized?" >&2
    elif [ "$FMA" = 1 ] && ! grep -Eq 'vfn?madd[0-9]+ps[[:space:]].*%?[yz]mm' "$B/mm.s"; then
      echo "run.sh: warning: vectorized but no FMAs in $B/mm.o - multiply and add not fused" >&2
    fi
  fi
fi

# ---- 4. Link with the harness and run it pinned to one core.
"$CLANG" -O3 -march=native "$ROOT/harness/harness.c" "$B/mm.o" -lm -o "$B/harness"

set +e
OUT=$(taskset -c "$CORE" "$B/harness" "$M" "$K" "$N" "$REPS" "$WARMUP")
RC=$?
set -e

# Insert the tile sizes after M,K,N and the kernel name at the end.
[ "$AUTO" = 1 ] && KERNEL=auto
echo "$OUT" | awk -F, -v mt="$MT" -v nt="$NT" -v kt="$KT" -v kern="$KERNEL" \
  'BEGIN{OFS=","} {print $1,$2,$3,mt,nt,kt,$4,$5,$6,$7,$8,kern}'

[ "${KEEP:-0}" = 1 ] || rm -rf "$B"
exit $RC
