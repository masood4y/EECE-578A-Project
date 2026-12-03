#!/usr/bin/env bash
# demo.sh - the live demo, step by step. Press Enter to move to the next step.
#
# Usage:  scripts/demo.sh             the planned demo (about 3 minutes of running)
#         scripts/demo.sh M K N       any shape someone asks for: the pass's pick,
#                                     then untiled vs the pass's tile
#         NOPAUSE=1 scripts/demo.sh   run straight through (for a rehearsal or a
#                                     recorded backup:  NOPAUSE=1 scripts/demo.sh | tee demo_backup.txt)
#
# Steps:
#   1. The input: plain linalg.matmul ops (two held-out shapes, plus an f64
#      matmul the pass must refuse).
#   2. The pass chooses: one remark per matmul, a warning for the f64 one.
#   3. After: the IR with apply=true (three scf.for loops around a smaller
#      matmul), and a note on the 8x32 register tile run.sh adds.
#   4. Run it: correctness check and GFLOP/s for no cache tile, a baseline's
#      tile, and the pass's tile.
#   5. The main result: the ablation table over all 17 shapes.
set -uo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
TILE_OPT=${TILE_OPT:-$ROOT/pass/build/bin/tile-opt}
REPS=${REPS:-3} WARMUP=${WARMUP:-1}
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT

BOLD=$'\e[1m' DIM=$'\e[2m' CYAN=$'\e[36m' RST=$'\e[0m'
step()  { echo; echo "${BOLD}== $* ==${RST}"; }
say()   { echo "${DIM}$*${RST}"; }
show()  { echo "${CYAN}\$ $*${RST}"; }
pause() {
  [ "${NOPAUSE:-0}" = 1 ] && return
  while read -r -t 0.01 _; do :; done     # drop keys pressed while something ran
  printf '%s' "${DIM}[Enter]${RST}"; read -r _
}

[ -x "$TILE_OPT" ] || { echo "tile-opt not built: run scripts/build_pass.sh" >&2; exit 1; }

matmul() {   # name M K N [elem]
  local e=${5:-f32}
  cat <<EOF
func.func @$1(%A: memref<${2}x${3}x$e>, %B: memref<${3}x${4}x$e>, %C: memref<${2}x${4}x$e>) {
  linalg.matmul ins(%A, %B : memref<${2}x${3}x$e>, memref<${3}x${4}x$e>)
                outs(%C : memref<${2}x${4}x$e>)
  return
}
EOF
}

# Print the matmul and loop lines of some IR, shortened to fit the screen.
ir_outline() {
  grep -E 'func.func|scf.for|linalg.matmul|outs\(' "$1" \
    | sed -E 's/^ {0,2}//; s/, strided<\[([0-9]+), 1\], offset: \?>/ (row stride \1)/g; s/\) outs\(/)\n            outs(/' \
    | cut -c1-150
}

# One timed kernel: label, then run.sh's args. Prints status and GFLOP/s.
bench() {
  local label=$1; shift
  LAST_G=0
  show "scripts/run.sh $*"
  local line
  line=$(REPS=$REPS WARMUP=$WARMUP "$ROOT/scripts/run.sh" "$@" 2> "$TMP/err") || true
  if [ -z "$line" ]; then echo "  failed:"; cat "$TMP/err"; return; fi
  IFS=, read -r _ _ _ mt nt kt st _ _ g err _ <<< "$line"
  LAST_G=$g
  local tile="${mt}x${nt}x${kt}"; [ "$tile" = 0x0x0 ] && tile="none"
  printf "  ${BOLD}%-24s${RST} tile %-11s %s (max rel. error %s)   ${BOLD}%7.1f GFLOP/s${RST}\n" \
    "$label" "$tile" "$st" "$err" "$g"
}

# Speedup of the pass over no cache tile and over a baseline.
ratios() {
  awk -v u="$1" -v b="$2" -v p="$3" -v name="$4" 'BEGIN {
    if (u > 0 && b > 0) printf "  -> the pass is %.2fx no cache tile and %.2fx %s\n", p / u, p / b, name }'
}

# ---- Any shape someone asks for ------------------------------------------------
if [ $# -eq 3 ]; then
  M=$1 K=$2 N=$3
  step "Your shape: ${M}x${K}x${N}"
  matmul mm "$M" "$K" "$N" > "$TMP/in.mlir"
  show "tile-opt in.mlir --select-tile-sizes=remarks=true"
  "$TILE_OPT" "$TMP/in.mlir" --select-tile-sizes=remarks=true \
    --mlir-print-op-on-diagnostic=false -o /dev/null 2>&1 | sed 's/^/  /'
  if ! "$TILE_OPT" "$TMP/in.mlir" --select-tile-sizes=remarks=true -o /dev/null 2>&1 | grep -q ' -> tile '; then
    say "No tile: the pass leaves this matmul untouched (see the warning above)."
    exit 0
  fi
  pause
  bench "no cache tile" "$M" "$K" "$N" 0 0 0
  bench "the pass's tile" "$M" "$K" "$N" auto
  exit 0
fi

# ---- 1. The input ------------------------------------------------------------
step "1. The input: plain linalg.matmul, no tiling"
{
  matmul conflict_shape 5120 1024 5120
  matmul no_conflict 2432 2432 2432
  matmul double_precision 256 256 256 f64
} > "$TMP/in.mlir"
show "cat in.mlir"
cat "$TMP/in.mlir"
say "Two held-out shapes (chosen after the model was frozen) and one f64 matmul."
say "5120x1024x5120: rows 20 KiB apart (a multiple of 4 KiB: L1 set conflicts)."
say "2432^3: rows 9.5 KiB apart (no conflicts)."
pause

# ---- 2. The pass chooses -----------------------------------------------------
step "2. The pass chooses a cache tile for each matmul"
show "tile-opt in.mlir --select-tile-sizes=remarks=true"
"$TILE_OPT" "$TMP/in.mlir" --select-tile-sizes=remarks=true \
  --mlir-print-op-on-diagnostic=false -o "$TMP/picked.mlir" 2>&1 | sed "s|$TMP/||; s/^/  /"
say "Tile = Mt x Nt x Kt (rows of C, columns of C, k-depth per cache tile)."
say "Conflict shape: Kt = 8. The B strip's Kt rows all land in the same L1 sets, which hold"
say "  12 lines (12 ways), so the model's L1 check rejects Kt > 12 (measured: Kt = 64 is ~20% slower)."
say "No-conflict shape: largest Kt that passes the checks (fewer reloads of the C block)."
say "f64: refused with a warning and left unchanged (the model assumes 4-byte f32)."
pause

# ---- 3. Before and after -------------------------------------------------------
step "3. After tiling (apply=true): the pass tiles the matmul itself"
"$TILE_OPT" "$TMP/in.mlir" --select-tile-sizes=apply=true -o "$TMP/after.mlir" 2> /dev/null
say "Before: the input from step 1 (one linalg.matmul per function)."
say "After:"
show "tile-opt in.mlir --select-tile-sizes=apply=true"
ir_outline "$TMP/after.mlir" | sed 's/^/  /'
say "Three scf.for loops (i, j, k) stepping by Mt, Nt, Kt around a smaller matmul on"
say "subviews. The k loop runs in order, so each C element is summed in the same"
say "order as before. Step 4 checks the result."
echo
say "Second level (run.sh): each cache tile is split into 8x32 register tiles and"
say "vectorized. An 8x32 block of C is 16 AVX-512 registers (8 rows x 2 x 16 floats);"
say "it stays in those registers for the whole k loop of the cache tile."
pause

# ---- 4. Run it -------------------------------------------------------------------
step "4. Run it: build, check against a double-precision reference, time ($REPS runs)"
say "5120x1024x5120 (conflict):"
say "(each run builds the kernel and times it: about 10 s; no need to press anything)"
say "Expected (exhaustive sweep): the pass about 1.8x no cache tile and 1.3x L2-fit."
bench "no cache tile" 5120 1024 5120 0 0 0;            g0=$LAST_G
bench "L2-fit (largest square)" 5120 1024 5120 256 256 256; g1=$LAST_G
bench "the pass" 5120 1024 5120 auto;                    g2=$LAST_G
ratios "$g0" "$g1" "$g2" "L2-fit"
pause
say "2432^3 (no conflicts):"
say "Expected (exhaustive sweep): the pass about 2.4x no cache tile and 1.1x Coleman-McKinley."
bench "no cache tile" 2432 2432 2432 0 0 0;            g0=$LAST_G
bench "Coleman-McKinley (L1)" 2432 2432 2432 128 128 8;  g1=$LAST_G
bench "the pass" 2432 2432 2432 auto;                    g2=$LAST_G
ratios "$g0" "$g1" "$g2" "Coleman-McKinley"
say "Same max error for every tile on each shape: consistent with identical results,"
say "as expected when tiling keeps each C element's summation order."
pause

# ---- 5. The main result ---------------------------------------------------------
step "5. Main result: regret vs the best of an exhaustive sweep, 17 shapes"
cat <<'EOF'
  Strategy                                  geo-mean   worst
  L1-fit (largest square in L1)               19.8%     50%
  L2-fit (largest square in L2)                7.6%     38%
  Coleman-McKinley, L2                         6.4%     32%
  Coleman-McKinley, L1                         4.6%     15%
  Model: capacity + traffic                    6.5%     14%
  Model: + L1 conflict check                   3.5%     11%
  Model: + largest-Kt tie-break (the pass)     1.5%      7%

  Held-out shapes (model frozen first): 1% geo-mean, 2% worst.
  Cost: 14-137 us to choose a tile, vs about 4 hours of sweeping.
EOF
say "Figures: results/figures/ (fig4_ablation.pdf is this table)."
