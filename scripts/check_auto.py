#!/usr/bin/env python3
"""check_auto.py - end-to-end check of the compiler pass.

For every shape in scripts/shapes.txt, run `scripts/run.sh M K N auto`
(tile-opt picks and applies the cache tile), then compare with the sweep:

  - the pass must pick the same tile as scripts/model.py --picks
  - the run must PASS the correctness check
  - its speed should match the sweep's measurement of that same tile
    (within 10%; the sweep ran on a different day, so expect some noise)
  - regret: its runtime vs the fastest tile in the sweep

Usage: scripts/check_auto.py [shape-group ...]
Writes results/auto.csv (raw run.sh lines) and results/auto_check.md.
With SET=heldout (or --set heldout): uses shapes_heldout.txt and
sweep_heldout.csv, and writes auto_heldout.csv and auto_check_heldout.md.
Run scripts/setup_bench.sh first.
"""
import csv
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import candidates as cand  # noqa: E402
import model  # noqa: E402

TOLERANCE = 0.10


def load_sweep(path):
    runs = {}
    with open(path) as f:
        for row in csv.DictReader(f):
            if row.get("kernel") != "reg" or row["status"] != "PASS":
                continue
            s = (int(row["M"]), int(row["K"]), int(row["N"]))
            t = (int(row["Mt"]), int(row["Nt"]), int(row["Kt"]))
            runs.setdefault(s, {})[t] = (float(row["median_s"]), float(row["gflops"]))
    return runs


def main(argv):
    argv = cand.use_set_flag(argv)
    shapes_path, sweep_path, suffix = cand.dataset()
    groups = set(argv[1:])
    sweep = load_sweep(sweep_path)
    shapes = [s for s in cand.read_shapes(shapes_path)
              if not groups or s[3] in groups]

    out_csv = os.path.join(ROOT, "results", f"auto{suffix}.csv")
    header = "M,K,N,Mt,Nt,Kt,status,median_s,iqr_s,gflops,max_rel_err,kernel"
    lines, md = [header], [
        "# End-to-end check: `run.sh M K N auto`", "",
        "The compiler pass (tile-opt --select-tile-sizes=apply=true) picks and "
        "applies the cache tile. *Same tile in sweep* is the sweep's "
        "measurement of the tile the pass picked; regret is against the "
        "fastest tile in the sweep.", "",
        "| Shape | Group | Pass picked | Same as prototype | Correct | GFLOP/s (auto) "
        "| GFLOP/s (same tile in sweep) | Ratio | Regret vs best |",
        "|---|---|---|---|---|---|---|---|---|"]
    problems = 0

    for M, K, N, group in shapes:
        reps, warm = cand.reps_for(M, K, N)
        env = dict(os.environ, REPS=str(reps), WARMUP=str(warm))
        print(f"running {M}x{K}x{N} auto ...", flush=True)
        r = subprocess.run([os.path.join(HERE, "run.sh"), str(M), str(K), str(N), "auto"],
                           capture_output=True, text=True, env=env)
        line = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else ""
        f = line.split(",")
        if len(f) != 12:
            md.append(f"| {M}×{K}×{N} | {group} | **run failed** | | | | | | |")
            print(r.stderr.strip(), file=sys.stderr)
            problems += 1
            continue
        lines.append(line)
        tile = (int(f[3]), int(f[4]), int(f[5]))
        status, sec, gf = f[6], float(f[7]), float(f[9])
        proto = model.pick((M, K, N), 0.75, True, False, large_kt=True)
        same_proto = tile == proto
        ref = sweep.get((M, K, N), {})
        if tile in ref:
            ratio = gf / ref[tile][1]
            ratio_s = f"{ratio:.2f}"
            ref_s = f"{ref[tile][1]:.1f}"
            ok_speed = abs(ratio - 1) <= TOLERANCE
        else:
            ratio_s, ref_s, ok_speed = "–", "not in sweep", True
        if ref:
            best = min(v[0] for v in ref.values())
            regret_s = f"{100 * (sec / best - 1):.0f}%"
        else:
            regret_s = "–"
        flag = "" if (same_proto and status == "PASS" and ok_speed) else " ⚠"
        problems += bool(flag)
        md.append(f"| {M}×{K}×{N} | {group} | {tile[0]}×{tile[1]}×{tile[2]} | "
                  f"{'yes' if same_proto else 'NO'} | {status} | {gf:.1f} | {ref_s} | "
                  f"{ratio_s}{flag} | {regret_s} |")

    md += ["", f"Ratio = auto GFLOP/s ÷ sweep GFLOP/s for the same tile; ⚠ marks a "
               f"different pick, a failed correctness check, or a ratio outside "
               f"1 ± {TOLERANCE:.2f}.", "",
           f"**{problems} problem(s).**" if problems else "**All shapes OK.**"]
    with open(out_csv, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    out_md = os.path.join(ROOT, "results", f"auto_check{suffix}.md")
    with open(out_md, "w") as fh:
        fh.write("\n".join(md) + "\n")
    print("\n".join(md))
    print(f"\nWrote {os.path.relpath(out_csv, ROOT)} and {os.path.relpath(out_md, ROOT)}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
