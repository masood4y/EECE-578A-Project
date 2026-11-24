#!/usr/bin/env bash
# counters.sh - count cache misses for a few tiles with perf (week 5, task 3).
#
# Usage:  scripts/counters.sh
#
# Needs perf:  sudo apt install linux-tools-common linux-tools-$(uname -r)
# and permission to read counters (scripts/setup_bench.sh sets this each boot).
#              sudo sysctl kernel.perf_event_paranoid=1
#
# Two experiments:
#   A. The conflict explanation: the same Mt x Nt at Kt = 8, 16, 64, on 2048^3
#      (rows 8 KiB apart, all in one L1 set) and on 2176^3 (padded, spread out).
#      If conflicts are the cause, L1 misses should jump with Kt on 2048^3 only.
#   B. The narrow-tile slowdown on 2048^3: 256x32x8 and 128x32x8 (29 GFLOP/s)
#      against 8x32x8 (46) and the model's pick 256x512x8 (69); plus 128x32x8
#      on the padded 2176^3, to see whether the slowdown needs power-of-two rows.
#   C. The conflict group, where Kt matters most (fig 5: about 25% slower above
#      Kt = 8): 3072^3 with the model's Mt x Nt (256x512) at Kt = 8, 16, 64.
#
# perf counts the whole harness run: setup, the correctness check, warm-up and
# timed runs. The matmul is almost all of it, so per-FLOP numbers are close,
# but compare rows of the same shape rather than reading them as exact.
# Writes results/counters.csv and prints a table.
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
CSV="$ROOT/results/counters.csv"
CORE=${CORE:-4} REPS=${REPS:-5} WARMUP=${WARMUP:-2}

command -v perf > /dev/null || { echo "perf not found (see the top of this script)" >&2; exit 2; }

RUNS=(
  "A 2048 2048 2048 128 128 8"
  "A 2048 2048 2048 128 128 16"
  "A 2048 2048 2048 128 128 64"
  "A 2176 2176 2176 128 128 8"
  "A 2176 2176 2176 128 128 16"
  "A 2176 2176 2176 128 128 64"
  "B 2048 2048 2048 256 32 8"
  "B 2048 2048 2048 128 32 8"
  "B 2048 2048 2048 8 32 8"
  "B 2048 2048 2048 256 512 8"
  "B 2176 2176 2176 128 32 8"
  "C 3072 3072 3072 256 512 8"
  "C 3072 3072 3072 256 512 16"
  "C 3072 3072 3072 256 512 64"
)

# Generic events work on any CPU. The L2 events are AMD Zen names; each is
# used only if this machine's perf knows it.
EVENTS="cycles:u,instructions:u,L1-dcache-loads:u,L1-dcache-load-misses:u"
L2_NAMES=()
# perf list is saved first: piping it into grep -q under "set -o pipefail" makes
# the pipe fail (grep stops early, perf gets SIGPIPE), so the events looked absent.
PERF_LIST=$(perf list 2>/dev/null || true)
for ev in l2_cache_req_stat.dc_access_in_l2 l2_cache_req_stat.ls_rd_blk_c; do
  if grep -qw "$ev" <<< "$PERF_LIST"; then
    EVENTS="$EVENTS,$ev:u"; L2_NAMES+=("$ev")
  fi
done
[ ${#L2_NAMES[@]} -gt 0 ] || echo "note: no AMD L2 events found; L1 only. Try: perf list | grep -i l2" >&2

mkdir -p "$ROOT/results"
echo "exp,M,K,N,Mt,Nt,Kt,gflops,event,count" > "$CSV"
for r in "${RUNS[@]}"; do
  read -r EXP M K N MT NT KT <<< "$r"
  B="$ROOT/build/${M}x${K}x${N}_t${MT}x${NT}x${KT}_reg"
  # Build (and check) once with run.sh, keeping the build directory.
  KEEP=1 REPS=1 WARMUP=0 "$ROOT/scripts/run.sh" "$M" "$K" "$N" "$MT" "$NT" "$KT" > /dev/null
  OUT=$(mktemp)
  LINE=$(perf stat -x, -o "$OUT" -e "$EVENTS" -- \
         taskset -c "$CORE" "$B/harness" "$M" "$K" "$N" "$REPS" "$WARMUP")
  G=$(echo "$LINE" | cut -d, -f7)
  # perf -x, lines: value,unit,event,...   (skip comments and "<not counted>")
  awk -F, -v p="$EXP,$M,$K,$N,$MT,$NT,$KT,$G" \
    '!/^#/ && NF > 3 && $1 ~ /^[0-9]+$/ {sub(/:u$/, "", $3); print p "," $3 "," $1}' \
    "$OUT" >> "$CSV"
  rm -f "$OUT"
  rm -rf "$B"
  echo "done: $EXP ${M}x${K}x${N} tile $MT $NT $KT  ($G GFLOP/s)"
done

python3 - "$CSV" "$REPS" "$WARMUP" <<'EOF'
import csv, sys
path, reps, warm = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
rows = {}
for r in csv.DictReader(open(path)):
    key = (r["exp"], int(r["M"]), int(r["K"]), int(r["N"]), int(r["Mt"]), int(r["Nt"]), int(r["Kt"]))
    rows.setdefault(key, {"gflops": r["gflops"]})[r["event"]] = int(r["count"])
l2a, l2m = "l2_cache_req_stat.dc_access_in_l2", "l2_cache_req_stat.ls_rd_blk_c"
print(f"\n{'':2}{'shape':>15} {'tile':>11} {'GFLOP/s':>8} {'IPC':>5} {'L1 miss%':>9} "
      f"{'L1 miss/kFLOP':>14} {'L2 acc/kFLOP':>13} {'L2 miss/kFLOP':>14}")
last = None
for key, d in rows.items():
    exp, M, K, N, mt, nt, kt = key
    if exp != last:
        print({"A": "A. conflicts: same Mt x Nt, Kt 8/16/64, power-of-two vs padded",
               "B": "B. narrow tiles (2048^3, and 2176^3 as a padded control)",
               "C": "C. conflict group: 3072^3, model's Mt x Nt, Kt 8/16/64"}[exp])
        last = exp
    kflop = 2.0 * M * K * N * (reps + warm) / 1e3
    def per(ev):
        return f"{d[ev] / kflop:.2f}" if ev in d else "-"
    ld, ms = d.get("L1-dcache-loads"), d.get("L1-dcache-load-misses")
    ipc = d["instructions"] / d["cycles"] if d.get("cycles") else float("nan")
    print(f"{exp:2}{f'{M}x{K}x{N}':>15} {f'{mt}x{nt}x{kt}':>11} {d['gflops']:>8} {ipc:5.2f} "
          f"{(f'{100 * ms / ld:.2f}' if ld and ms else '-'):>9} {per('L1-dcache-load-misses'):>14} "
          f"{per(l2a):>13} {per(l2m):>14}")
print("\nper kFLOP = count / (2*M*K*N * runs / 1000), runs = warm-up + timed.")
EOF
