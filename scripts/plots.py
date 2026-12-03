#!/usr/bin/env python3
"""plots.py - the report's figures, drawn from the sweep data.

Usage: scripts/plots.py
Reads  results/sweep.csv and results/sweep_heldout.csv (the held-out set is
       optional; figures use whatever is present).
Writes results/figures/fig{1..5}_*.pdf (vector, for LaTeX) and .png.

  fig1_regret_by_shape   regret of the model and the strongest baselines,
                         per shape, with the +-3% noise band
  fig2_model_accuracy    predicted traffic vs measured runtime, all candidates,
                         three shapes; tiles the checks reject marked
  fig3_landscape         runtime heatmaps over Mt x Nt (conflict and
                         no-conflict shape), model pick and optimum marked
  fig4_ablation          geometric-mean and worst-case regret as each rule is
                         added, next to the baselines
  fig5_kt_sensitivity    best GFLOP/s at each Kt, per shape group

Every number is recomputed from the CSVs with the same code model.py uses,
so the figures always match results/model_eval*.md.
"""
import math
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                      # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import candidates as cand        # noqa: E402
import coleman_mckinley as cm    # noqa: E402
import model                     # noqa: E402

OUT = os.path.join(ROOT, "results", "figures")

# ---- Style (validated categorical palette; marker shapes as second encoding).
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, AXIS = "#e1e0d9", "#c3c2b7"
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
NOISE = "#f1f0ec"
BLUES = LinearSegmentedColormap.from_list(
    "blues", ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"])

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8.5,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.linewidth": 0.8,
    "axes.titlesize": 9, "axes.titlecolor": INK, "axes.titleweight": "bold",
    "xtick.color": MUTED, "ytick.color": MUTED,
    "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
    "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "legend.fontsize": 8,
    "savefig.dpi": 200, "savefig.bbox": "tight", "pdf.fonttype": 42,
})

STRATEGIES = [   # name, colour, marker, picker
    ("Model (in the pass)", BLUE, "o",
     lambda s: model.pick(s, 0.75, True, False, large_kt=True)),
    ("Coleman–McKinley, L1", ORANGE, "s", lambda s: cm.pick(s, cm.L1_ELEMS)[0]),
    ("Coleman–McKinley, L2", AQUA, "D", lambda s: cm.pick(s, cm.L2_ELEMS)[0]),
    ("L2-fit (square)", YELLOW, "^", lambda s: model.largest_square(s, model.L2["size"])),
]

ABLATION = [     # name, is_model, picker
    ("L1-fit (square)", False, lambda s: model.largest_square(s, model.L1["size"])),
    ("L2-fit (square)", False, lambda s: model.largest_square(s, model.L2["size"])),
    ("Coleman–McKinley, L2", False, lambda s: cm.pick(s, cm.L2_ELEMS)[0]),
    ("Coleman–McKinley, L1", False, lambda s: cm.pick(s, cm.L1_ELEMS)[0]),
    ("Capacity + traffic", True, lambda s: model.pick(s, 0.75, False, False)),
    ("+ L1 conflict check", True, lambda s: model.pick(s, 0.75, True, False)),
    ("+ largest-Kt tie-break\n(full model)", True,
     lambda s: model.pick(s, 0.75, True, False, large_kt=True)),
]


def shape_label(s):
    M, K, N = s
    return f"{M}³" if M == K == N else f"{M}×{K}×{N}"


def load_sets():
    """[(shape, group, heldout?, {tile: seconds})] for every shape with data."""
    out = []
    for name, held in [("", False), ("heldout", True)]:
        shapes_path, sweep_path, _ = cand.dataset(name)
        if not os.path.exists(sweep_path) or not os.path.exists(shapes_path):
            continue
        runs = model.load(sweep_path)
        for M, K, N, g in cand.read_shapes(shapes_path):
            if (M, K, N) in runs:
                out.append(((M, K, N), g, held, runs[(M, K, N)]))
    return out


def regret(tiles, t):
    """Regret of tile t, or None if it was not measured."""
    if t is None or t not in tiles:
        return None
    return tiles[t] / min(tiles.values()) - 1


def gmean_regret(values):
    v = [x for x in values if x is not None]
    return math.exp(sum(math.log1p(x) for x in v) / len(v)) - 1 if v else float("nan")


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"))
    plt.close(fig)
    print(f"  results/figures/{name}.pdf / .png")


def style_grid(ax, axis="y"):
    ax.grid(axis=axis, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


# ---- Figure 1: regret by shape ------------------------------------------------

def fig1(data):
    n = len(data)
    fig, ax = plt.subplots(figsize=(6.4, 0.24 * n + 1.0))
    band = ax.axvspan(0, 3, color=NOISE, zorder=0, label="±3% run-to-run noise")
    h = 0.17
    split = next((j for j, d in enumerate(data) if d[2]), None)
    gap = 0.9 if split is not None else 0.0            # space before held-out shapes
    ypos = [n - 1 - j + (gap if split is not None and j < split else 0) for j in range(n)]
    handles = []
    for i, (name, col, mk, fn) in enumerate(STRATEGIES):
        xs, ys = [], []
        for j, (s, _, _, tiles) in enumerate(data):
            r = regret(tiles, fn(s))
            if r is not None:
                xs.append(100 * r)
                ys.append(ypos[j] + (1.5 - i) * h)
        ax.hlines(ys, 0, xs, color=col, linewidth=1.0, zorder=2)
        handles.append(ax.scatter(xs, ys, s=22, marker=mk, color=col, edgecolor="white",
                                  linewidth=0.6, zorder=3, label=name))
    ax.set_yticks(ypos, [f"{shape_label(s)}  ({g})" for s, g, _, _ in data])
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(min(ypos) - 0.6, max(ypos) + 0.6)
    ax.set_xlim(-0.6, None)   # room so markers at 0 are not cut in half
    ax.set_xlabel("Regret vs the fastest tile measured (%)")
    style_grid(ax, "x")
    if split is not None:
        ymid = (ypos[split - 1] + ypos[split]) / 2
        ax.axhline(ymid, color=AXIS, linewidth=0.8, linestyle=(0, (3, 3)))
        right = ax.get_xlim()[1]
        ax.text(right, ymid + 0.12, "Design shapes ↑", ha="right", va="bottom",
                fontsize=7.5, color=INK2)
        ax.text(right, ymid - 0.12, "Held-out shapes (model frozen) ↓", ha="right",
                va="top", fontsize=7.5, color=INK2)
    ax.legend(handles + [band], [hd.get_label() for hd in handles] + [band.get_label()],
              ncol=3, loc="lower left", bbox_to_anchor=(-0.02, 1.0),
              handletextpad=0.3, columnspacing=1.2)
    ax.set_title("Regret of each strategy's tile, per shape", loc="left", pad=34)
    save(fig, "fig1_regret_by_shape")


# ---- Figure 2: model accuracy -------------------------------------------------

def fig2(data):
    pick = {s: (g, tiles) for s, g, _, tiles in data}
    wanted = [s for s in [(2048, 2048, 2048), (2304, 2304, 2304), (4096, 1024, 4096)] if s in pick]
    if not wanted:
        wanted = list(pick)[:3]
    fig, axes = plt.subplots(1, len(wanted), figsize=(7.0, 2.6), sharey=True)
    axes = axes if len(wanted) > 1 else [axes]
    for ax, s in zip(axes, wanted):
        g, tiles = pick[s]
        best = min(tiles.values())
        M, K, N = s
        ok_x, ok_y, bad_x, bad_y, xs, ys = [], [], [], [], [], []
        for t, sec in tiles.items():
            if t[0] == 0:
                continue
            q = model.traffic(M, K, N, *t)
            y = sec / best
            passes = (model.working_set(*t) <= 0.75 * model.L2["size"]
                      and model.l1_conflict_ok(M, K, N, *t))
            (ok_x if passes else bad_x).append(q)
            (ok_y if passes else bad_y).append(y)
            xs.append(q); ys.append(sec)
        qmin = min(xs)
        ax.scatter([x / qmin for x in bad_x], bad_y, s=12, marker="x", color=ORANGE,
                   linewidth=0.8, label="Rejected by capacity or conflict check", zorder=2)
        ax.scatter([x / qmin for x in ok_x], ok_y, s=14, marker="o", color=BLUE,
                   edgecolor="white", linewidth=0.4, label="Passes the checks", zorder=3)
        mp = model.pick(s, 0.75, True, False, large_kt=True)
        if mp in tiles:
            ax.scatter([model.traffic(M, K, N, *mp) / qmin], [tiles[mp] / best], s=70,
                       facecolor="none", edgecolor=INK, linewidth=1.2, zorder=4,
                       label="Model's pick")
        ax.set_xscale("log")
        ticks = [t for t in (1, 2, 5, 10, 20, 50, 100) if t <= max(xs) / qmin * 1.2]
        ax.set_xticks(ticks, [str(t) for t in ticks])
        ax.minorticks_off()
        rho = model.spearman(xs, ys)
        ax.set_title(f"{shape_label(s)} ({g})\nSpearman ρ = {rho:.2f}", loc="left",
                     fontsize=8.5)
        ax.set_xlabel("Predicted traffic Q (÷ minimum)")
        style_grid(ax, "both")
    axes[0].set_ylabel("Runtime ÷ best runtime")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 0.0))
    fig.suptitle("Predicted traffic vs measured runtime, every candidate tile (ρ: rank correlation over all tiles)",
                 x=0.02, ha="left", fontsize=9, fontweight="bold", color=INK, y=1.03)
    fig.tight_layout()
    save(fig, "fig2_model_accuracy")


# ---- Figure 3: search landscape -----------------------------------------------

def fig3(data):
    pick = {s: (g, tiles) for s, g, _, tiles in data}
    wanted = [s for s in [(2048, 2048, 2048), (2304, 2304, 2304)] if s in pick] or list(pick)[:2]
    fig, axes = plt.subplots(1, len(wanted), figsize=(7.0, 2.9))
    axes = axes if len(wanted) > 1 else [axes]
    for ax, s in zip(axes, wanted):
        g, tiles = pick[s]
        M, K, N = s
        flops = 2.0 * M * K * N
        mp = model.pick(s, 0.75, True, False, large_kt=True)
        kt = mp[2]
        best_t = min((t for t in tiles if t[0]), key=tiles.get)
        mts = sorted({t[0] for t in tiles if t[0] and t[2] == kt})
        nts = sorted({t[1] for t in tiles if t[1] and t[2] == kt})
        grid = [[(flops / tiles[(m, n, kt)] / 1e9) if (m, n, kt) in tiles else float("nan")
                 for n in nts] for m in mts]
        vals = [v for r in grid for v in r if not math.isnan(v)]
        im = ax.imshow(grid, cmap=BLUES, origin="lower", aspect="auto",
                       vmin=min(vals), vmax=max(vals))
        for i, r in enumerate(grid):
            for j, v in enumerate(r):
                if not math.isnan(v):
                    light = v > min(vals) + 0.55 * (max(vals) - min(vals))
                    ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=7,
                            color="white" if light else INK)
        if mp[0] in mts and mp[1] in nts:
            ax.add_patch(plt.Rectangle((nts.index(mp[1]) - 0.5, mts.index(mp[0]) - 0.5), 1, 1,
                                       fill=False, edgecolor=ORANGE, linewidth=2.0))
        # Dashed box on the fastest tile's Mt x Nt cell, even when its Kt differs from
        # the Kt shown; the title then says which Kt it was and how much faster it ran.
        bt_note = ""
        if best_t[2] != kt:
            gap = (tiles[mp] / tiles[best_t] - 1) * 100 if mp in tiles else float("nan")
            bt_note = (f"\nfastest: {best_t[0]}×{best_t[1]}×{best_t[2]}, "
                       f"{gap:.1f}% faster than the pick")
        if best_t[0] in mts and best_t[1] in nts:
            xy = (nts.index(best_t[1]) - 0.38, mts.index(best_t[0]) - 0.38)
            ax.add_patch(plt.Rectangle(xy, 0.76, 0.76, fill=False, edgecolor="white",
                                       linewidth=2.6))
            ax.add_patch(plt.Rectangle(xy, 0.76, 0.76, fill=False, edgecolor=INK,
                                       linewidth=1.2, linestyle=(0, (2, 1.5))))
        ax.set_xticks(range(len(nts)), [str(n) for n in nts])
        ax.set_yticks(range(len(mts)), [str(m) for m in mts])
        ax.set_xlabel("Nt (columns of C per tile)")
        ax.set_ylabel("Mt (rows of C per tile)")
        ax.set_title(f"{shape_label(s)} ({g}), Kt = {kt}{bt_note}", loc="left", fontsize=8.5)
        ax.spines[:].set_visible(False)
        cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03)
        cb.set_label("GFLOP/s", color=INK2)
        cb.outline.set_visible(False)
    handles = [plt.Rectangle((0, 0), 1, 1, fill=False, edgecolor=ORANGE, linewidth=2.0),
               plt.Rectangle((0, 0), 1, 1, fill=False, edgecolor=INK, linewidth=1.0,
                             linestyle=(0, (2, 1.5)))]
    fig.legend(handles, ["Model's pick", "Fastest tile measured (Mt × Nt; any Kt)"], ncol=2,
               loc="upper center", bbox_to_anchor=(0.5, 0.0))
    fig.suptitle("GFLOP/s over Mt × Nt, at the Kt the model chose",
                 x=0.02, ha="left", fontsize=9, fontweight="bold", color=INK, y=1.04)
    fig.tight_layout()
    save(fig, "fig3_landscape")


# ---- Figure 4: ablation -------------------------------------------------------

def fig4(data, name="fig4_ablation", figsize=(6.2, 2.9), scale=1.0):
    rows = []
    for label, is_model, fn in ABLATION:
        rs = [regret(tiles, fn(s)) for s, _, _, tiles in data]
        rs = [r for r in rs if r is not None]
        rows.append((label, is_model, 100 * gmean_regret(rs), 100 * max(rs)))
    fig, ax = plt.subplots(figsize=figsize)
    xmax = max(r[3] for r in rows) * 1.25
    pad = 0.012 * xmax
    ys = list(range(len(rows)))[::-1]
    for y, (label, is_model, gm, worst) in zip(ys, rows):
        col = BLUE if is_model else "#b9b7ae"
        ax.barh(y, gm, height=0.55, color=col, zorder=2)
        # geo-mean at the end of its bar
        ax.text(gm + pad, y, f"{gm:.1f}%", va="center", fontsize=7.5 * scale, color=INK,
                fontweight="bold")
        # worst shape: a tick with its value beside it
        ax.plot([worst, worst], [y - 0.27, y + 0.27], color=INK2, linewidth=1.4 * scale, zorder=3)
        ax.text(worst + pad, y, f"worst {worst:.0f}%", va="center",
                fontsize=6.5 * scale, color=INK2)
    ax.set_yticks(ys, [r[0] for r in rows])
    ax.tick_params(axis="both", labelsize=8.5 * scale)
    split = sum(1 for r in rows if not r[1])
    ax.axhline(ys[split - 1] - 0.5, color=AXIS, linewidth=0.8)
    ax.set_xlabel("Regret vs best tile (%): bar = geometric mean over shapes; tick = worst shape",
                  fontsize=8.5 * scale)
    ax.set_xlim(0, xmax)
    style_grid(ax, "x")
    ax.tick_params(axis="y", length=0)
    ax.set_title(f"Baselines (gray) and the model as each rule is added (blue), "
                 f"{len(data)} shapes", loc="left", fontsize=9 * scale)
    save(fig, name)


# ---- Figure 5: Kt sensitivity -------------------------------------------------

def fig5(data):
    groups = {"conflict group": [], "pow2 + nonsquare": [], "no conflicts": []}
    for s, g, _, tiles in data:
        if g == "conflict":
            groups["conflict group"].append((s, tiles))
        elif g in ("pow2", "nonsquare"):
            groups["pow2 + nonsquare"].append((s, tiles))
        elif g in ("noconflict", "partial"):
            groups["no conflicts"].append((s, tiles))
    fig, axes = plt.subplots(1, 3, figsize=(7.6, 2.6), sharey=True)
    for ax, (gname, items), col in zip(axes, groups.items(), [ORANGE, ORANGE, BLUE]):
        for s, tiles in items:
            kts = sorted({t[2] for t in tiles if t[0]})
            best = min(tiles.values())
            ys = [best / min(v for t, v in tiles.items() if t[0] and t[2] == k) for k in kts]
            ax.plot(kts, ys, color=col, linewidth=1.2, alpha=0.85, marker="o", markersize=3)
        ax.set_xscale("log", base=2)
        ax.set_xticks([8, 32, 128, 512], ["8", "32", "128", "512"])
        ax.set_xticks([16, 64, 256], minor=True)
        ax.xaxis.set_minor_formatter(plt.NullFormatter())
        ax.axvline(12, color=AXIS, linewidth=0.8, linestyle=(0, (3, 3)))
        ax.text(12 * 1.05, 0.02, "12 = L1 ways", fontsize=6.5, color=MUTED,
                transform=ax.get_xaxis_transform())
        ax.set_xlabel("Kt")
        ax.set_title(f"{gname} ({len(items)})", loc="left")
        style_grid(ax, "both")
        ax.set_xlim(6.5, 600)
    axes[0].set_ylabel("Best speed at this Kt\n÷ best speed at any Kt")
    fig.suptitle("How the best achievable speed depends on Kt (one line per shape)",
                 x=0.02, ha="left", fontsize=9, fontweight="bold", color=INK, y=1.03)
    fig.tight_layout()
    save(fig, "fig5_kt_sensitivity")


def main():
    data = load_sets()
    if not data:
        print("no sweep data found (results/sweep.csv)")
        return 1
    print(f"{len(data)} shapes "
          f"({sum(not d[2] for d in data)} design, {sum(d[2] for d in data)} held-out); writing:")
    fig1(data)
    fig2(data)
    fig3(data)
    fig4(data)
    fig5(data)
    return 0


if __name__ == "__main__":
    sys.exit(main())
