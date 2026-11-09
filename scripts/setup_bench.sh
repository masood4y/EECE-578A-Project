#!/usr/bin/env bash
# setup_bench.sh - prepare this machine for benchmarking after a reboot.
#
# Usage:  scripts/setup_bench.sh          set everything up
#         scripts/setup_bench.sh --undo   go back to power-saving settings
#
# None of these settings survive a reboot, so run this before every
# benchmarking session. It asks for your password (sudo) once.
set -uo pipefail

CORE=${CORE:-4}   # the core run.sh pins to
OK=1
ok()   { printf '  [ ok ] %s\n' "$*"; }
warn() { printf '  [warn] %s\n' "$*"; OK=0; }

# Write a value to every core's cpufreq file of the given name.
set_all() {
  local file=$1 value=$2 f
  for f in /sys/devices/system/cpu/cpu[0-9]*/cpufreq/"$file"; do
    [ -e "$f" ] && echo "$value" | sudo tee "$f" > /dev/null
  done
}

if [ "${1:-}" = "--undo" ]; then
  echo "Restoring power-saving settings..."
  set_all scaling_governor powersave
  [ -e /sys/devices/system/cpu/cpu0/cpufreq/energy_performance_preference ] &&
    set_all energy_performance_preference balance_performance
  echo "  governor: $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor)"
  exit 0
fi

sudo -v || { echo "sudo is needed to change these settings" >&2; exit 1; }
echo "Setting up for benchmarking..."

# 1. CPU frequency governor -> performance (all cores).
set_all scaling_governor performance
gov=$(cat /sys/devices/system/cpu/cpu"$CORE"/cpufreq/scaling_governor 2>/dev/null)
[ "$gov" = performance ] && ok "governor: performance" || warn "governor is '$gov', not performance"

# 2. AMD energy-performance preference (amd-pstate). Usually set by the
#    governor already; set it explicitly in case it isn't.
EPP=/sys/devices/system/cpu/cpu"$CORE"/cpufreq/energy_performance_preference
if [ -e "$EPP" ]; then
  set_all energy_performance_preference performance 2>/dev/null
  [ "$(cat "$EPP")" = performance ] && ok "energy preference: performance" \
    || warn "energy preference is '$(cat "$EPP")'"
fi

# 3. Allow perf to read hardware counters without root.
sudo sysctl -q kernel.perf_event_paranoid=1
[ "$(cat /proc/sys/kernel/perf_event_paranoid)" -le 1 ] && ok "perf counters: enabled" \
  || warn "perf_event_paranoid is still $(cat /proc/sys/kernel/perf_event_paranoid)"

# 4. Check: plugged in? (Battery mode can lower clock speeds.)
ac=""
for s in /sys/class/power_supply/*; do
  [ "$(cat "$s/type" 2>/dev/null)" = Mains ] && ac=$(cat "$s/online" 2>/dev/null)
done
case "$ac" in
  1) ok "power: on AC" ;;
  0) warn "power: ON BATTERY - plug in before benchmarking" ;;
  *) warn "power: could not tell if the laptop is plugged in" ;;
esac

# 5. Check: the benchmark core is a full-speed core.
max=$(cat /sys/devices/system/cpu/cpu"$CORE"/cpufreq/cpuinfo_max_freq 2>/dev/null)
best=$(cat /sys/devices/system/cpu/cpu[0-9]*/cpufreq/cpuinfo_max_freq 2>/dev/null | sort -n | tail -1)
if [ -n "$max" ] && [ "$max" = "$best" ]; then
  ok "core $CORE: fast core ($((max / 1000)) MHz max)"
else
  warn "core $CORE max is $((${max:-0} / 1000)) MHz but the fastest core reaches $((${best:-0} / 1000)) MHz"
fi

# 6. Check: perf works.
if command -v perf > /dev/null &&
   perf stat -e L1-dcache-load-misses true 2>&1 | grep -q "L1-dcache-load-misses" &&
   ! perf stat -e L1-dcache-load-misses true 2>&1 | grep -q "not supported"; then
  ok "perf: L1 miss counter works"
else
  warn "perf: not installed or counters unavailable (sudo apt install linux-tools-common linux-tools-\$(uname -r))"
fi

# 7. Check: nothing heavy is running.
load=$(cut -d' ' -f1 /proc/loadavg)
awk -v l="$load" 'BEGIN{exit !(l < 1.0)}' && ok "system load: $load" \
  || warn "system load is $load - close other programs for clean timings"

echo
if [ "$OK" = 1 ]; then
  echo "Ready. Run benchmarks with scripts/run.sh (pinned to core $CORE)."
else
  echo "Set up, but check the warnings above before trusting timings."
fi
