#!/usr/bin/env bash
# recheck.sh - rerun a few tiles several times to see whether their sweep
# numbers hold or were run-to-run noise.
#
# Usage:  scripts/recheck.sh            (ROUNDS=3 by default)
#         ROUNDS=5 scripts/recheck.sh
#
# The tiles are run in rounds (every tile once, then every tile again, ...)
# so that slow drift, such as the machine warming up, hits all tiles alike.
# Each tile list includes the model's pick on that shape as a reference.
#
# Writes results/recheck.csv (round,<run.sh CSV line>) and prints a summary:
# GFLOP/s in the sweep vs the min / median / max of the reruns.
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
CSV="$ROOT/results/recheck.csv"
SWEEP="$ROOT/results/sweep.csv"
ROUNDS=${ROUNDS:-3}

# M K N  Mt Nt Kt   (sweep GFLOP/s noted for reference)
# 2304^3 at Kt = 32 (fig 3): three cells well below their neighbours.
# (2048^3's slow narrow tiles were already rerun by counters.sh, experiment B.)
TILES=(
  "2304 2304 2304 16 64 32"     # 53: dip
  "2304 2304 2304 16 32 32"     # 81: its neighbour
  "2304 2304 2304 16 128 32"    # 85: its neighbour
  "2304 2304 2304 32 64 32"     # 75: dip
  "2304 2304 2304 64 64 32"     # 92: its neighbour
  "2304 2304 2304 16 256 32"    # 74: dip
  "2304 2304 2304 256 256 32"   # 123: model's pick (reference)
)

gov=$(cat /sys/devices/system/cpu/cpu4/cpufreq/scaling_governor 2>/dev/null || echo unknown)
[ "$gov" = performance ] || echo "warning: governor is '$gov'. Run scripts/setup_bench.sh first." >&2

mkdir -p "$ROOT/results"
echo "round,M,K,N,Mt,Nt,Kt,status,median_s,iqr_s,gflops,max_rel_err,kernel" > "$CSV"
for r in $(seq 1 "$ROUNDS"); do
  for t in "${TILES[@]}"; do
    read -r M K N MT NT KT <<< "$t"
    LINE=$(REPS=5 WARMUP=2 "$ROOT/scripts/run.sh" "$M" "$K" "$N" "$MT" "$NT" "$KT") || true
    echo "$r,$LINE" >> "$CSV"
    printf 'round %d/%d  %sx%sx%s tile %s %s %s: %s GFLOP/s\n' \
      "$r" "$ROUNDS" "$M" "$K" "$N" "$MT" "$NT" "$KT" "$(echo "$LINE" | cut -d, -f10)"
  done
done

python3 - "$CSV" "$SWEEP" <<'EOF'
import csv, statistics, sys
recheck, sweep_path = sys.argv[1], sys.argv[2]
sweep = {}
try:
    for row in csv.reader(open(sweep_path)):
        if len(row) >= 10 and row[6] == "PASS":
            sweep[tuple(map(int, row[:6]))] = float(row[9])
except FileNotFoundError:
    pass
runs = {}
for row in csv.DictReader(open(recheck)):
    if row["status"] != "PASS":
        continue
    key = tuple(int(row[k]) for k in ("M", "K", "N", "Mt", "Nt", "Kt"))
    runs.setdefault(key, []).append(float(row["gflops"]))
print(f"\n{'shape':>16} {'tile':>12} {'sweep':>7} {'min':>7} {'median':>7} {'max':>7} {'spread':>7}")
for key, g in runs.items():
    M, K, N, mt, nt, kt = key
    med = statistics.median(g)
    sw = sweep.get(key)
    print(f"{f'{M}x{K}x{N}':>16} {f'{mt}x{nt}x{kt}':>12} "
          f"{(f'{sw:.1f}' if sw else '-'):>7} {min(g):7.1f} {med:7.1f} {max(g):7.1f} "
          f"{(max(g) - min(g)) / med * 100:6.1f}%")
print("\nspread = (max - min) / median of the reruns. If the sweep value sits inside")
print("the rerun range, the sweep number holds; if not, it was a one-off.")
EOF
