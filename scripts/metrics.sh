#!/usr/bin/env bash
# metrics.sh - week 5 task 2: what the model costs and saves.
#
# Usage:  scripts/metrics.sh            (about 2-3 minutes)
#
# Measures three things and writes results/metrics.md (a table for the report)
# and results/metrics_raw.csv (every measurement):
#
#  1. Selection time: how long --select-tile-sizes takes per matmul.
#     One call is too fast to time reliably, so each shape is put into a module
#     with COPIES functions (default 200), the pass runs on one thread
#     (--mlir-disable-threading), and MLIR's own pass timer (--mlir-timing)
#     reports the pass's time. Per matmul = pass time / COPIES; median of
#     TRIALS runs (default 5). Also: wall time of a whole tile-opt call on one
#     matmul, for scale.
#  2. Exhaustive-search cost: what the sweep spent per shape. The sweep did not
#     log its run time, so it is estimated from results/sweep*.csv:
#       candidates x (build + launch overhead) + sum of (warm-up + timed runs) x median
#     The overhead per candidate is measured here (run.sh on a tiny shape).
#     This leaves out the harness's correctness check and setup, so it is a
#     lower bound on what the sweep really took.
#  3. Code size: .text bytes of the kernel object (mm.o) with no cache tile
#     vs. the model's tile (run.sh ... auto), for a few shapes.
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
TILE_OPT=${TILE_OPT:-$ROOT/pass/build/bin/tile-opt}
COPIES=${COPIES:-200} TRIALS=${TRIALS:-5}
RAW="$ROOT/results/metrics_raw.csv"
MD="$ROOT/results/metrics.md"
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT

[ -x "$TILE_OPT" ] || { echo "error: $TILE_OPT not built; run scripts/build_pass.sh" >&2; exit 1; }
command -v size > /dev/null || { echo "error: 'size' not found (sudo apt install binutils)" >&2; exit 1; }
gov=$(cat /sys/devices/system/cpu/cpu4/cpufreq/scaling_governor 2>/dev/null || echo unknown)
[ "$gov" = performance ] || echo "warning: governor is '$gov'. Run scripts/setup_bench.sh first." >&2

mkdir -p "$ROOT/results"
echo "metric,M,K,N,value,unit" > "$RAW"

shapes() {   # every shape in shapes.txt and shapes_heldout.txt: "M K N"
  cat "$ROOT/scripts/shapes.txt" "$ROOT/scripts/shapes_heldout.txt" 2>/dev/null \
    | sed 's/#.*//' | awk 'NF >= 3 {print $1, $2, $3}'
}

matmul_func() {   # name M K N
  cat <<EOF
func.func @$1(%A: memref<${2}x${3}xf32>, %B: memref<${3}x${4}xf32>,
              %C: memref<${2}x${4}xf32>) {
  linalg.matmul ins(%A, %B : memref<${2}x${3}xf32>, memref<${3}x${4}xf32>)
                outs(%C : memref<${2}x${4}xf32>)
  return
}
EOF
}

now_ns() { date +%s%N; }

# ---- 1. Selection time ---------------------------------------------------------
echo "1/3  selection time (${COPIES} matmuls per module, ${TRIALS} trials per shape)"
while read -r M K N; do
  F="$TMP/many.mlir"
  : > "$F"
  for i in $(seq 1 "$COPIES"); do matmul_func "mm$i" "$M" "$K" "$N" >> "$F"; done
  for t in $(seq 1 "$TRIALS"); do
    S=$(taskset -c 4 "$TILE_OPT" "$F" --select-tile-sizes --mlir-disable-threading \
          --mlir-timing --mlir-timing-display=list -o /dev/null 2>&1 \
        | awk '/SelectTileSizes/ {print $1; exit}')
    [ -n "$S" ] || { echo "error: no SelectTileSizes line in --mlir-timing output" >&2; exit 1; }
    echo "select_s_per_matmul,$M,$K,$N,$(awk -v s="$S" -v c="$COPIES" 'BEGIN{printf "%.9f", s/c}'),s" >> "$RAW"
  done
  # Whole tile-opt process on one matmul (start-up, parse, pass, print).
  matmul_func mm "$M" "$K" "$N" > "$TMP/one.mlir"
  for t in $(seq 1 "$TRIALS"); do
    a=$(now_ns)
    taskset -c 4 "$TILE_OPT" "$TMP/one.mlir" --select-tile-sizes -o /dev/null
    b=$(now_ns)
    echo "tileopt_wall_s,$M,$K,$N,$(awk -v d=$((b - a)) 'BEGIN{printf "%.6f", d/1e9}'),s" >> "$RAW"
  done
  echo "     ${M}x${K}x${N}: done"
done < <(shapes)

# ---- 2. Overhead per sweep candidate (build + link + launch) --------------------
echo "2/3  per-candidate build overhead (run.sh on 512^3, kernel time ~1 ms)"
for t in 1 2 3; do
  a=$(now_ns)
  REPS=1 WARMUP=0 "$ROOT/scripts/run.sh" 512 512 512 64 64 64 > /dev/null
  b=$(now_ns)
  echo "candidate_overhead_s,512,512,512,$(awk -v d=$((b - a)) 'BEGIN{printf "%.3f", d/1e9}'),s" >> "$RAW"
done

# ---- 3. Code size ---------------------------------------------------------------
echo "3/3  code size (.text of mm.o): no cache tile vs the model's tile"
for s in "2048 2048 2048" "2304 2304 2304" "128 768 3072"; do
  read -r M K N <<< "$s"
  KEEP=1 REPS=1 WARMUP=0 "$ROOT/scripts/run.sh" "$M" "$K" "$N" 0 0 0 > /dev/null
  KEEP=1 REPS=1 WARMUP=0 "$ROOT/scripts/run.sh" "$M" "$K" "$N" auto > "$TMP/auto.csv"
  for kind in untiled auto; do
    if [ $kind = untiled ]; then B="$ROOT/build/${M}x${K}x${N}_t0x0x0_reg"; else B="$ROOT/build/${M}x${K}x${N}_auto"; fi
    T=$(size -A "$B/mm.o" | awk '$1 == ".text" {print $2}')
    echo "text_bytes_$kind,$M,$K,$N,$T,bytes" >> "$RAW"
    rm -rf "$B"
  done
  echo "     ${M}x${K}x${N}: tile $(cut -d, -f4-6 "$TMP/auto.csv" | tr , x)"
done

# ---- Summary --------------------------------------------------------------------
python3 - "$RAW" "$MD" "$ROOT" "$COPIES" <<'EOF'
import csv, os, statistics, sys
raw, md, root, copies = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])

vals = {}
for r in csv.DictReader(open(raw)):
    key = (r["metric"], int(r["M"]), int(r["K"]), int(r["N"]))
    vals.setdefault(key, []).append(float(r["value"]))
med = {k: statistics.median(v) for k, v in vals.items()}

def reps_for(M, K, N):              # same rule as sweep.sh
    return (5, 2) if 2.0 * M * K * N >= 2 ** 34 else (20, 5)

overhead = med[("candidate_overhead_s", 512, 512, 512)]
sweep = {}                           # shape -> (candidates, kernel seconds)
for name in ("sweep.csv", "sweep_heldout.csv"):
    p = os.path.join(root, "results", name)
    if not os.path.exists(p):
        continue
    for r in csv.DictReader(open(p)):
        if r.get("kernel", "reg") != "reg":
            continue
        s = (int(r["M"]), int(r["K"]), int(r["N"]))
        reps, warm = reps_for(*s)
        n, t = sweep.get(s, (0, 0.0))
        sweep[s] = (n + 1, t + (reps + warm) * float(r["median_s"] or 0))

def lab(M, K, N):
    return f"{M}³" if M == K == N else f"{M}×{K}×{N}"

def sci(x):                          # 9.1e6 -> "9×10⁶"
    m, e = f"{x:.0e}".split("e")
    sup = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")
    return f"{m}×10{str(int(e)).translate(sup)}"

def fmt_time(s):
    if s < 1e-3: return f"{s * 1e6:.0f} µs"
    if s < 1:    return f"{s * 1e3:.1f} ms"
    if s < 120:  return f"{s:.0f} s"
    if s < 7200: return f"{s / 60:.0f} min"
    return f"{s / 3600:.1f} h"

L = []
L.append("# Week 5 metrics\n")
L.append(f"Selection time: median over trials of (pass time ÷ {copies}), one thread, "
         "from `--mlir-timing`. tile-opt call: wall time of the whole process on one matmul.")
L.append("Sweep cost: estimated as candidates × build overhead "
         f"({overhead:.2f} s, measured) + Σ (warm-up + timed runs) × median run time. "
         "Excludes the harness's correctness check, so it is a lower bound.\n")
L.append("| Shape | Model: selection | tile-opt call | Sweep: candidates | Sweep: est. time | Ratio |")
L.append("|---|---:|---:|---:|---:|---:|")
tot_sel = tot_sweep = 0.0
shapes = sorted({(k[1], k[2], k[3]) for k in med if k[0] == "select_s_per_matmul"},
                key=lambda s: s[0] * s[1] * s[2])
for s in shapes:
    sel = med[("select_s_per_matmul", *s)]
    call = med.get(("tileopt_wall_s", *s), float("nan"))
    n, kt = sweep.get(s, (0, 0.0))
    est = n * overhead + kt
    tot_sel += sel; tot_sweep += est
    ratio = sci(est / sel) if n else "–"
    L.append(f"| {lab(*s)} | {fmt_time(sel)} | {fmt_time(call)} | {n or '–'} | "
             f"{fmt_time(est) if n else '–'} | {ratio} |")
L.append(f"| **all {len(shapes)}** | **{fmt_time(tot_sel)}** | | | **{fmt_time(tot_sweep)}** | |\n")

L.append("Code size: `.text` bytes of the kernel object `mm.o` (register tile in both).\n")
L.append("| Shape | No cache tile | Model's tile | Change |")
L.append("|---|---:|---:|---:|")
for k in sorted(med):
    if k[0] == "text_bytes_untiled":
        s = k[1:]
        u, a = med[k], med.get(("text_bytes_auto", *s))
        if a is not None:
            L.append(f"| {lab(*s)} | {u:,.0f} | {a:,.0f} | {a - u:+,.0f} ({(a / u - 1) * 100:+.0f}%) |")

open(md, "w").write("\n".join(L) + "\n")
print("\n".join(L))
print(f"\nWritten: {md}")
EOF
