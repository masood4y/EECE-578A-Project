#!/usr/bin/env python3
"""analyze.py - summarize results/sweep.csv.

Usage:
  scripts/analyze.py                     write results/analysis.md
  scripts/analyze.py --heatmap M K N     also make a heatmap for that shape
                                         (default: the first noconflict shape)

Writes:
  results/analysis.md          tables: coverage, best tile, baseline regret
  results/baselines.csv        the same numbers, one row per shape and strategy
  results/heatmap_MxKxN.png    runtime over Mt x Nt at the best Kt
                               (needs matplotlib; otherwise a text heatmap
                               goes into analysis.md)

With SET=heldout (or --set heldout): reads shapes_heldout.txt and
sweep_heldout.csv, writes analysis_heldout.md and baselines_heldout.csv.

Regret of a strategy on a shape = its runtime / the fastest runtime - 1
(0 = it found the best tile; 0.5 = 50% slower). Averages across shapes are
geometric means of runtime / best, minus 1.
"""
import csv
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import candidates as cand  # noqa: E402  (same folder)

L1_BYTES = 48 * 1024
L2_BYTES = 1024 * 1024
L3_BYTES = 16 * 1024 * 1024


def ws(mt, nt, kt):
    """Working set of one cache tile in bytes (f32)."""
    return 4 * (mt * kt + kt * nt + mt * nt)


def load(path, kernel="reg"):
    runs, fails = {}, []
    with open(path) as f:
        for row in csv.DictReader(f):
            if row.get("kernel", "reg") != kernel:
                continue
            shape = (int(row["M"]), int(row["K"]), int(row["N"]))
            tile = (int(row["Mt"]), int(row["Nt"]), int(row["Kt"]))
            if row["status"] != "PASS":
                fails.append((shape, tile, row["max_rel_err"]))
                continue
            runs.setdefault(shape, {})[tile] = (float(row["median_s"]),
                                                float(row["iqr_s"]),
                                                float(row["gflops"]))
    return runs, fails


def largest_square(tiles, limit):
    """Largest T with (T, T, T) a candidate and working set <= limit."""
    best = None
    for (mt, nt, kt) in tiles:
        if mt == nt == kt and mt > 0 and ws(mt, nt, kt) <= limit:
            if best is None or mt > best[0]:
                best = (mt, nt, kt)
    return best


def strategies(shape, tiles):
    """Baseline name -> tile. The fit baselines are chosen from all candidates
    for the shape, so a missing run shows as missing rather than silently
    being replaced by a smaller tile."""
    allc = cand.candidates(*shape)
    s = {"no cache tile": (0, 0, 0),
         "fixed 32^3": (32, 32, 32),
         "fixed 64^3": (64, 64, 64),
         "L1-fit (square)": largest_square(allc, L1_BYTES),
         "L2-fit (square)": largest_square(allc, L2_BYTES)}
    return {k: v for k, v in s.items() if v is not None and v in tiles}


def fmt_tile(t):
    return "none" if t == (0, 0, 0) else "%d×%d×%d" % t


def shape_name(s):
    return "%d×%d×%d" % s


def heatmap(runs, shape, out_png):
    """Runtime over Mt x Nt at the best tile's Kt. Returns markdown lines."""
    tiles = runs[shape]
    best_tile = min((t for t in tiles if t != (0, 0, 0)), key=lambda t: tiles[t][0])
    kt = best_tile[2]
    mts = sorted({t[0] for t in tiles if t[2] == kt and t[0] > 0})
    nts = sorted({t[1] for t in tiles if t[2] == kt and t[1] > 0})
    grid = [[tiles.get((mt, nt, kt), (None,))[0] for nt in nts] for mt in mts]
    best_t = tiles[best_tile][0]

    lines = ["", f"### Heatmap: {shape_name(shape)}, Kt = {kt}", "",
             "GFLOP/s for each Mt (rows) × Nt (columns); ** marks the best tile; "
             "blank = not a candidate.", "",
             "| Mt \\ Nt | " + " | ".join(str(n) for n in nts) + " |",
             "|---|" + "---|" * len(nts)]
    flops = 2.0 * shape[0] * shape[1] * shape[2]
    for mt, row in zip(mts, grid):
        cells = []
        for nt, t in zip(nts, row):
            if t is None:
                cells.append("")
            else:
                g = flops / t / 1e9
                cells.append(f"**{g:.0f}**" if (mt, nt, kt) == best_tile else f"{g:.0f}")
        lines.append(f"| {mt} | " + " | ".join(cells) + " |")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        lines += ["", "(Install matplotlib for a PNG: `sudo apt install python3-matplotlib`.)"]
        return lines

    fig, ax = plt.subplots(figsize=(1.2 + 0.9 * len(nts), 1.0 + 0.6 * len(mts)))
    data = [[(flops / t / 1e9) if t is not None else float("nan") for t in row] for row in grid]
    im = ax.imshow(data, cmap="viridis", aspect="auto", origin="lower")
    ax.set_xticks(range(len(nts)), [str(n) for n in nts])
    ax.set_yticks(range(len(mts)), [str(m) for m in mts])
    ax.set_xlabel("Nt (columns of C per tile)")
    ax.set_ylabel("Mt (rows of C per tile)")
    ax.set_title(f"{shape_name(shape)}, Kt = {kt}: GFLOP/s")
    for i, row in enumerate(data):
        for j, v in enumerate(row):
            if not math.isnan(v):
                ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=8,
                        color="white" if v < (max(x for r in data for x in r if not math.isnan(x)) * 0.6) else "black",
                        fontweight="bold" if (mts[i], nts[j], kt) == best_tile else "normal")
    fig.colorbar(im, ax=ax, label="GFLOP/s")
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    lines += ["", f"PNG: `{os.path.relpath(out_png, ROOT)}`"]
    return lines


def main(argv):
    argv = cand.use_set_flag(argv)
    shapes_path, csv_path, suffix = cand.dataset()
    if not os.path.exists(csv_path):
        print(f"no {csv_path}")
        return 1
    runs, fails = load(csv_path)
    shapes_meta = {(m, k, n): g for m, k, n, g in cand.read_shapes(shapes_path)}
    order = [s for s in shapes_meta if s in runs] + sorted(s for s in runs if s not in shapes_meta)

    md = ["# Sweep analysis", "",
          f"Source: `{os.path.relpath(csv_path, ROOT)}` ({sum(len(v) for v in runs.values())} passing runs, "
          f"{len(fails)} failing).", ""]

    # ---- Coverage.
    md += ["## Coverage", "",
           "| Shape | Group | Candidates | Passed | Missing |", "|---|---|---|---|---|"]
    for s in order:
        expected = set(cand.candidates(*s))
        got = set(runs[s])
        md.append(f"| {shape_name(s)} | {shapes_meta.get(s, '')} | {len(expected)} | "
                  f"{len(got & expected)} | {len(expected - got)} |")
    if fails:
        md += ["", "**Failing runs** (wrong results; investigate before trusting the data):", ""]
        md += [f"- {shape_name(s)} tile {fmt_tile(t)}: max relative error {e}" for s, t, e in fails]

    # ---- Best tile and spread.
    md += ["", "## Best tile per shape", "",
           "Working set = 4 × (Mt·Kt + Kt·Nt + Mt·Nt) bytes for the best tile; "
           "*fits in* = the smallest cache level it fits (L1d 48 KiB, L2 1 MiB, "
           "L3 16 MiB). Candidates were limited to working sets ≤ 1 MiB.", "",
           "| Shape | Group | Best tile | Best GFLOP/s | No cache tile | Best ÷ no tile "
           "| Best ÷ worst | Working set | Fits in | % of L2 |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    level_count = {}
    for s in order:
        tiles = runs[s]
        bt = min(tiles, key=lambda t: tiles[t][0])
        worst = max(tiles, key=lambda t: tiles[t][0])
        none = tiles.get((0, 0, 0))
        if bt == (0, 0, 0):
            ws_cells = "– | – | –"
            level_count["none"] = level_count.get("none", 0) + 1
        else:
            w = ws(*bt)
            lvl = "L1" if w <= L1_BYTES else "L2" if w <= L2_BYTES else \
                  "L3" if w <= L3_BYTES else "memory"
            level_count[lvl] = level_count.get(lvl, 0) + 1
            ws_cells = f"{w / 1024:.0f} KiB | {lvl} | {100 * w / L2_BYTES:.0f}%"
        speed = (f"{none[2]:.1f} | {none[0] / tiles[bt][0]:.2f}×" if none else "– | –")
        md.append(f"| {shape_name(s)} | {shapes_meta.get(s, '')} | {fmt_tile(bt)} | "
                  f"{tiles[bt][2]:.1f} | {speed} | {tiles[worst][0] / tiles[bt][0]:.2f}× | "
                  f"{ws_cells} |")
    parts = [f"{n} in {lvl}" for lvl, n in sorted(level_count.items())]
    md += ["", f"Smallest cache the best tile fits in: {', '.join(parts)} "
               f"(of {len(order)} shapes)."]

    # ---- Baseline regret.
    names = ["no cache tile", "fixed 32^3", "fixed 64^3", "L1-fit (square)", "L2-fit (square)"]
    md += ["", "## Baseline regret", "",
           "Regret = runtime ÷ best runtime − 1. 0% means the baseline picked the best tile.", "",
           "| Shape | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    ratios = {n: [] for n in names}
    rows = []
    for s in order:
        tiles = runs[s]
        best_t = min(v[0] for v in tiles.values())
        strat = strategies(s, tiles)
        cells = []
        for n in names:
            if n in strat:
                r = tiles[strat[n]][0] / best_t
                ratios[n].append(r)
                cells.append(f"{100 * (r - 1):.0f}% ({fmt_tile(strat[n])})" if n.endswith("fit (square)")
                             else f"{100 * (r - 1):.0f}%")
                rows.append({"M": s[0], "K": s[1], "N": s[2], "group": shapes_meta.get(s, ""),
                             "strategy": n, "tile": fmt_tile(strat[n]),
                             "gflops": tiles[strat[n]][2], "regret": r - 1})
            else:
                cells.append("–")
        md.append(f"| {shape_name(s)} | " + " | ".join(cells) + " |")
    geo = []
    for n in names:
        v = ratios[n]
        geo.append(f"**{100 * (math.exp(sum(map(math.log, v)) / len(v)) - 1):.0f}%**" if v else "–")
    md.append("| **geometric mean** | " + " | ".join(geo) + " |")
    md += ["", "Fixed tiles that do not divide a shape (or break the register-tile "
           "rules) are shown as –. L1-fit and L2-fit are the largest square "
           "candidate tiles whose working set fits in 48 KiB and 1 MiB."]

    with open(os.path.join(ROOT, "results", f"baselines{suffix}.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["M", "K", "N", "group", "strategy", "tile", "gflops", "regret"])
        w.writeheader()
        w.writerows(rows)

    # ---- Heatmap.
    hm = None
    if len(argv) == 5 and argv[1] == "--heatmap":
        hm = tuple(int(x) for x in argv[2:5])
    else:
        hm = next((s for s in order if shapes_meta.get(s) == "noconflict"), order[0] if order else None)
    if hm in runs:
        md += heatmap(runs, hm, os.path.join(ROOT, "results", "heatmap_%dx%dx%d.png" % hm))

    out = os.path.join(ROOT, "results", f"analysis{suffix}.md")
    with open(out, "w") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md))
    print(f"\nWrote {os.path.relpath(out, ROOT)} and results/baselines{suffix}.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
