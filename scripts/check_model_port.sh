#!/usr/bin/env bash
# check_model_port.sh - the C++ model (model-check) must pick exactly the same
# tiles as the Python prototype (scripts/model.py --picks).
#
# Checks the benchmark shapes plus 3000 random shapes.
set -uo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
MC=${MODEL_CHECK:-$ROOT/pass/build/bin/model-check}
[ -x "$MC" ] || { echo "error: $MC not built; run scripts/build_pass.sh" >&2; exit 1; }

TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT

python3 - > "$TMP/random.txt" <<'PY'
import random
random.seed(578)
dims = [8, 16, 24, 32, 48, 64, 96, 128, 136, 192, 256, 384, 512, 640, 768,
        1024, 1088, 1152, 1280, 1536, 2048, 2176, 2304, 2432, 2560, 2816,
        3072, 3328, 4096, 5120]
for _ in range(3000):
    print(random.choice(dims), random.choice(dims), random.choice(dims))
PY

fail=0
for f in "$ROOT/scripts/shapes.txt" "$TMP/random.txt"; do
  name=$(basename "$f")
  n=$(sed 's/#.*//' "$f" | awk 'NF >= 3' | wc -l)
  if diff <(python3 "$ROOT/scripts/model.py" --picks "$f") <("$MC" "$f") > "$TMP/diff"; then
    echo "PASS  $name: C++ and Python agree on all $n shapes"
  else
    echo "FAIL  $name: picks differ (Python <, C++ >):"
    head -20 "$TMP/diff"
    fail=1
  fi
done
exit $fail
