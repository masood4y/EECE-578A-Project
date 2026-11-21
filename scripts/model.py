#!/usr/bin/env python3
"""model.py - prototype the tile-size model against measured sweep data.

Usage:
  scripts/model.py                    evaluate all model variants
  scripts/model.py --alpha 0.75       capacity fraction of L2 (default 0.75)
  scripts/model.py --l1-slack 1.0     an L1 set may hold up to slack x ways
                                      lines from one strip (default 1.0)
  scripts/model.py --picks [FILE]     print the v2b pick for every shape in
                                      FILE (default shapes.txt) as
                                      "M K N Mt Nt Kt"; no sweep data needed

Note: tuning --alpha or --l1-slack on the same sweep you evaluate on makes
the result look better than it is. Pick values on some shapes and report
regret on the others.

For every shape in results/sweep.csv, each model variant picks one tile using
only the model (no measurements). The pick is then looked up in the sweep to
get its real runtime, and compared with the fastest tile measured.

Variants (each adds one rule to the previous):
  v1  capacity + traffic : working set <= alpha * L2; pick lowest traffic Q
  v2  + L1 conflicts     : register-kernel strips (A: RM x Kt, B: Kt x RN)
                           must each fit in L1 without any set getting more
                           lines than it has ways
  v2b + large Kt         : v2, but among tiles with equal traffic take the
                           largest Kt: the register kernel loads and stores its
                           C block once per k block, so fewer k blocks is better
  v3  + L2 conflicts     : v2 plus: cache-tile blocks must not overload any
                           L2 set (approximate: L2 set bits depend on
                           physical pages)
Baselines for comparison: L1-fit and L2-fit (largest square tile that fits),
and Coleman-McKinley's TSS adapted to this setting (coleman_mckinley.py),
targeting L1 (CM-L1) or L2 (CM-L2).

Writes results/model_eval.md and prints it. With SET=heldout (or --set
heldout): reads shapes_heldout.txt / sweep_heldout.csv and writes
model_eval_heldout.md.
"""
import csv
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import candidates as cand  # noqa: E402
import coleman_mckinley as cm  # noqa: E402

# ---- Machine model (AMD Ryzen AI 5 340, one Zen 5 core).
LINE = 64                                  # bytes per cache line
F32 = 4                                    # bytes per element
L = LINE // F32                            # f32 elements per line = 16
L1 = dict(size=48 * 1024, ways=12, sets=64)
L2 = dict(size=1024 * 1024, ways=16, sets=1024)
RM, RN = cand.RM, cand.RN                  # register tile 8 x 32
L1_SLACK = 1.0                             # set by --l1-slack


def lines(x):
    """Cache lines occupied by a row of x f32 elements (row starts on a line)."""
    return -(-x // L)


# ---- Model pieces -----------------------------------------------------------

def working_set(mt, nt, kt):
    """Bytes one cache tile occupies, counted in whole lines (proposal eq. 1)."""
    return LINE * (mt * lines(kt) + kt * lines(nt) + mt * lines(nt))


def traffic(M, K, N, mt, nt, kt):
    """Lines moved into the cache for the whole matmul (proposal eq. 2):
    C tile stays resident across the k loop; A and B tiles are reloaded."""
    return (M / mt) * (N / nt) * ((K / kt) * (mt * lines(kt) + kt * lines(nt))
                                  + 2 * mt * lines(nt))


def max_lines_per_set(stride, rows, row_bytes, sets):
    """Largest number of lines any one cache set receives from a block of
    `rows` rows, each `row_bytes` long and `stride` bytes apart, starting on a
    line boundary. Blocks are checked one at a time: where two blocks sit
    relative to each other changes from tile to tile."""
    count = {}
    nl = -(-row_bytes // LINE)
    for r in range(rows):
        first = (r * stride) // LINE
        for l in range(nl):
            s = (first + l) % sets
            count[s] = count.get(s, 0) + 1
    return max(count.values()) if count else 0


def l1_conflict_ok(M, K, N, mt, nt, kt):
    """Register kernel: per k step it reads RM values from an A strip and a
    row of RN values from a B strip; across the cache tile's k loop the
    strips A[RM x Kt] and B[Kt x RN] must stay in L1."""
    kt_eff = kt if kt else K               # no cache tile: k loop runs over all K
    a = max_lines_per_set(K * F32, RM, kt_eff * F32, L1["sets"])   # A strip: RM x Kt
    b = max_lines_per_set(N * F32, kt_eff, RN * F32, L1["sets"])   # B strip: Kt x RN
    limit = L1_SLACK * L1["ways"]
    return a <= limit and b <= limit


def l2_conflict_ok(M, K, N, mt, nt, kt):
    """Cache tile's A, B and C blocks must fit in L2 without overloading a set
    (assumes contiguous physical pages; see module docstring)."""
    w, s = L2["ways"], L2["sets"]
    return (max_lines_per_set(K * F32, mt, kt * F32, s) <= w       # A block: Mt x Kt
            and max_lines_per_set(N * F32, kt, nt * F32, s) <= w   # B block: Kt x Nt
            and max_lines_per_set(N * F32, mt, nt * F32, s) <= w)  # C block: Mt x Nt


# ---- Variants ---------------------------------------------------------------

def pick(shape, alpha, use_l1c, use_l2c, large_kt=False):
    """Model pick for one shape: lowest traffic among tiles passing the checks.
    Ties (equal traffic, to 9 significant digits) go to the smaller working
    set, then smaller Kt; with large_kt, to the largest Kt instead."""
    M, K, N = shape
    best, best_key = None, None
    for t in cand.candidates(M, K, N):
        mt, nt, kt = t
        if mt == 0:
            continue
        if working_set(mt, nt, kt) > alpha * L2["size"]:
            continue
        if use_l1c and not l1_conflict_ok(M, K, N, mt, nt, kt):
            continue
        if use_l2c and not l2_conflict_ok(M, K, N, mt, nt, kt):
            continue
        q = float(f"{traffic(M, K, N, mt, nt, kt):.9g}")   # equal traffic -> tie
        key = (q, -kt) if large_kt else (q, working_set(mt, nt, kt), kt)
        if best_key is None or key < best_key:
            best, best_key = t, key
    return best


def largest_square(shape, limit):
    best = None
    for t in cand.candidates(*shape):
        mt, nt, kt = t
        if mt == nt == kt and mt > 0 and 4 * (mt * kt + kt * nt + mt * nt) <= limit:
            if best is None or mt > best[0]:
                best = t
    return best


def spearman(xs, ys):
    """Spearman rank correlation (average ranks for ties)."""
    def ranks(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
                j += 1
            for k in range(i, j + 1):
                r[order[k]] = (i + j) / 2.0
            i = j + 1
        return r
    rx, ry = ranks(xs), ranks(ys)
    n = len(xs)
    mx, my = sum(rx) / n, sum(ry) / n
    cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    vx = math.sqrt(sum((a - mx) ** 2 for a in rx))
    vy = math.sqrt(sum((b - my) ** 2 for b in ry))
    return cov / (vx * vy) if vx and vy else float("nan")


# ---- Evaluation ---------------------------------------------------------------

def load(path):
    runs = {}
    with open(path) as f:
        for row in csv.DictReader(f):
            if row.get("kernel", "reg") != "reg" or row["status"] != "PASS":
                continue
            s = (int(row["M"]), int(row["K"]), int(row["N"]))
            t = (int(row["Mt"]), int(row["Nt"]), int(row["Kt"]))
            runs.setdefault(s, {})[t] = float(row["median_s"])
    return runs


def fmt(t):
    return "–" if t is None else ("none" if t == (0, 0, 0) else "%d×%d×%d" % t)


def main(argv):
    global L1_SLACK
    argv = cand.use_set_flag(argv)
    shapes_path, sweep_path, suffix = cand.dataset()
    alpha = 0.75
    if "--alpha" in argv:
        alpha = float(argv[argv.index("--alpha") + 1])
    if "--l1-slack" in argv:
        L1_SLACK = float(argv[argv.index("--l1-slack") + 1])
    if "--picks" in argv:
        i = argv.index("--picks")
        path = argv[i + 1] if i + 1 < len(argv) and not argv[i + 1].startswith("--") \
            else shapes_path
        for M, K, N, _ in cand.read_shapes(path):
            t = pick((M, K, N), alpha, True, False, large_kt=True) or (0, 0, 0)
            print(M, K, N, *t)
        return 0
    runs = load(sweep_path)
    meta = {(m, k, n): g for m, k, n, g in cand.read_shapes(shapes_path)}
    order = [s for s in meta if s in runs] + sorted(s for s in runs if s not in meta)

    variants = [
        ("L1-fit", lambda s: largest_square(s, L1["size"])),
        ("L2-fit", lambda s: largest_square(s, L2["size"])),
        ("CM-L1", lambda s: cm.pick(s, cm.L1_ELEMS)[0]),
        ("CM-L2", lambda s: cm.pick(s, cm.L2_ELEMS)[0]),
        ("v1 cap+traffic", lambda s: pick(s, alpha, False, False)),
        ("v2 +L1 conflicts", lambda s: pick(s, alpha, True, False)),
        ("v2b +large Kt", lambda s: pick(s, alpha, True, False, large_kt=True)),
        ("v3 +L2 conflicts", lambda s: pick(s, alpha, True, True)),
    ]

    md = ["# Model evaluation", "",
          f"Capacity fraction α = {alpha} of L2; L1 slack = {L1_SLACK} "
          f"(up to {L1_SLACK * L1['ways']:g} lines per L1 set). Each variant picks a tile per shape "
          "from the model alone; regret = its measured runtime ÷ the fastest "
          "measured runtime − 1.", "",
          "## Picks and regret", "",
          "| Shape | Group | Best measured | " + " | ".join(n for n, _ in variants) + " |",
          "|---|---|---|" + "---|" * len(variants)]
    ratios = {n: [] for n, _ in variants}
    for s in order:
        tiles = runs[s]
        best_t = min(tiles, key=tiles.get)
        cells = []
        for name, fn in variants:
            t = fn(s)
            if t is None or t not in tiles:
                cells.append(f"{fmt(t)} (not run)" if t else "no pick")
                continue
            r = tiles[t] / tiles[best_t]
            ratios[name].append(r)
            cells.append(f"{100 * (r - 1):.0f}% {fmt(t)}")
        md.append(f"| {'%d×%d×%d' % s} | {meta.get(s, '')} | {fmt(best_t)} | " + " | ".join(cells) + " |")
    geo = []
    for name, _ in variants:
        v = ratios[name]
        geo.append(f"**{100 * (math.exp(sum(map(math.log, v)) / len(v)) - 1):.0f}%**" if v else "–")
    md.append("| **geometric mean** | | | " + " | ".join(geo) + " |")

    # ---- Which Kt the L1 conflict check allows, next to the measured best.
    md += ["", "## L1 conflict check", "",
           "Kt values the check allows (any Mt, Nt), and the Kt of the fastest measured tile.", "",
           "| Shape | Group | Allowed Kt | Best measured Kt |", "|---|---|---|---|"]
    for s in order:
        M, K, N = s
        ok = sorted({t[2] for t in runs[s] if t[0] and l1_conflict_ok(M, K, N, *t)})
        bk = min((t for t in runs[s] if t[0]), key=runs[s].get)[2]
        md.append(f"| {'%d×%d×%d' % s} | {meta.get(s, '')} | {', '.join(map(str, ok)) or 'none'} | {bk} |")

    # ---- Model accuracy: does lower predicted traffic mean faster?
    md += ["", "## Model accuracy", "",
           "Spearman rank correlation between predicted traffic Q and measured "
           "runtime, over all tiled candidates of each shape (1 = perfect "
           "ordering, 0 = no relation). Second column: the same, using only "
           "candidates that pass the capacity and L1 conflict checks.", "",
           "| Shape | Group | ρ (all) | ρ (passing v2 checks) | candidates passing |", "|---|---|---|---|---|"]
    for s in order:
        M, K, N = s
        xs, ys, xs2, ys2 = [], [], [], []
        for t, sec in runs[s].items():
            if t[0] == 0:
                continue
            q = traffic(M, K, N, *t)
            xs.append(q); ys.append(sec)
            if working_set(*t) <= alpha * L2["size"] and l1_conflict_ok(M, K, N, *t):
                xs2.append(q); ys2.append(sec)
        r2 = f"{spearman(xs2, ys2):.2f}" if len(xs2) > 2 else "–"
        md.append(f"| {'%d×%d×%d' % s} | {meta.get(s, '')} | {spearman(xs, ys):.2f} | {r2} | {len(xs2)} of {len(xs)} |")

    out = os.path.join(ROOT, "results", f"model_eval{suffix}.md")
    with open(out, "w") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md))
    print(f"\nWrote {os.path.relpath(out, ROOT)}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv))
    except BrokenPipeError:          # e.g. piped into head
        os._exit(0)
