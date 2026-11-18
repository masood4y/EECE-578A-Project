#!/usr/bin/env bash
# sweep.sh - time every candidate tile size for every shape in shapes.txt.
#
# Usage:  scripts/sweep.sh [group ...]
#   With no arguments, sweeps all shapes. With group names (control, pow2,
#   conflict, noconflict, nonsquare), sweeps only those groups.
#
# Results are appended to results/sweep.csv, one line per run.
# With SET=name (e.g. SET=heldout scripts/sweep.sh), uses scripts/shapes_name.txt
# and results/sweep_name.csv instead. The sweep is
# resumable: anything already in sweep.csv is skipped, so you can stop it
# (Ctrl-C) and start it again without losing work. Failures and warnings go
# to results/sweep_failures.log and the sweep carries on.
#
# Large shapes (>= 2^34 flops, i.e. 2048^3 and up) use REPS=5 WARMUP=2;
# smaller ones use REPS=20 WARMUP=5.
set -uo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
SFX=${SET:+_$SET}
SHAPES="$ROOT/scripts/shapes${SFX}.txt"
CSV="$ROOT/results/sweep${SFX}.csv"
LOG="$ROOT/results/sweep${SFX}_failures.log"
[ -f "$SHAPES" ] || { echo "error: no $SHAPES" >&2; exit 1; }
KERNEL=${KERNEL:-reg}
HEADER="M,K,N,Mt,Nt,Kt,status,median_s,iqr_s,gflops,max_rel_err,kernel"
mkdir -p "$ROOT/results"

# ---- Pre-flight checks.
gov=$(cat /sys/devices/system/cpu/cpu"${CORE:-4}"/cpufreq/scaling_governor 2>/dev/null || echo unknown)
if [ "$gov" != performance ]; then
  echo "warning: governor is '$gov', not performance. Run scripts/setup_bench.sh first." >&2
  read -r -p "Continue anyway? [y/N] " ans
  [ "$ans" = y ] || exit 1
fi

if [ ! -s "$CSV" ]; then
  echo "$HEADER" > "$CSV"
elif [ "$(head -1 "$CSV")" != "$HEADER" ]; then
  echo "error: $CSV has an unexpected header; move it aside first." >&2
  exit 1
fi

# ---- Build the work list: shape + candidate, minus what is already done.
declare -A DONE=()
NDONE=0
while IFS=, read -r m k n mt nt kt _ _ _ _ _ kern; do
  DONE["$m,$k,$n,$mt,$nt,$kt,$kern"]=1
  NDONE=$((NDONE + 1))
done < <(tail -n +2 "$CSV")

WORK=()
while read -r M K N GROUP; do
  if [ $# -gt 0 ]; then
    want=0; for g in "$@"; do [ "$g" = "$GROUP" ] && want=1; done
    [ "$want" = 1 ] || continue
  fi
  while read -r MT NT KT; do
    [ -n "${DONE["$M,$K,$N,$MT,$NT,$KT,$KERNEL"]:-}" ] && continue
    WORK+=("$M $K $N $MT $NT $KT")
  done < <(python3 "$ROOT/scripts/candidates.py" "$M" "$K" "$N")
done < <(sed 's/#.*//' "$SHAPES" | awk 'NF >= 3 {print $1, $2, $3, $4}')

TOTAL=${#WORK[@]}
echo "Runs to do: $TOTAL (already done: $NDONE)"
[ "$TOTAL" = 0 ] && exit 0

# ---- Run.
START=$(date +%s)
i=0
for job in "${WORK[@]}"; do
  i=$((i + 1))
  read -r M K N MT NT KT <<< "$job"
  if awk -v f="$((2 * M * K * N))" 'BEGIN{exit !(f >= 2^34)}'; then
    reps=5; warm=2
  else
    reps=20; warm=5
  fi

  ERR=$(mktemp)
  LINE=$(KERNEL=$KERNEL REPS=$reps WARMUP=$warm "$ROOT/scripts/run.sh" \
         "$M" "$K" "$N" "$MT" "$NT" "$KT" 2> "$ERR")
  RC=$?

  # A result line (PASS or FAIL) is always recorded; anything unusual is logged.
  if [[ "$LINE" == *,PASS,* || "$LINE" == *,FAIL,* ]]; then
    echo "$LINE" >> "$CSV"
  fi
  if [ "$RC" != 0 ] || [ -s "$ERR" ]; then
    {
      echo "== $(date '+%F %T')  $M x $K x $N  tile $MT $NT $KT  exit $RC"
      [ -n "$LINE" ] && echo "result: $LINE"
      cat "$ERR"
    } >> "$LOG"
  fi
  rm -f "$ERR"

  # Progress: run i of total, result, rough time left.
  el=$(( $(date +%s) - START ))
  left=$(( el * (TOTAL - i) / i ))
  g=$(echo "$LINE" | cut -d, -f10)
  st=$(echo "$LINE" | cut -d, -f7)
  printf '[%d/%d] %sx%sx%s tile %s %s %s: %s %s GFLOP/s  (about %dh%02dm left)\n' \
    "$i" "$TOTAL" "$M" "$K" "$N" "$MT" "$NT" "$KT" "${st:-ERROR}" "${g:--}" \
    $((left / 3600)) $(((left % 3600) / 60))
done

echo "Done. Results in $CSV"
[ -s "$LOG" ] && echo "Check $LOG for failures and warnings."
exit 0
