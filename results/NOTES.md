# Results notes

Running log of findings for the EECE 578 project (cache-model-driven tile-size
selection in MLIR). Numbers are GFLOP/s unless stated; higher is better.

## Setup

- **Machine:** AMD Ryzen AI 5 340 laptop, Ubuntu, on AC power.
  Benchmarks pinned to CPU 4 (a full Zen 5 core, 4.9 GHz max) with the
  `performance` governor (`scripts/setup_bench.sh`).
- **Caches (per core unless noted):**

  | Level | Size | Line | Ways | Sets |
  |---|---|---|---|---|
  | L1d | 48 KiB | 64 B | 12 | 64 |
  | L2 | 1 MiB | 64 B | 16 | 1024 |
  | L3 | 16 MiB (shared) | 64 B | 16 | |

- **Toolchain:** LLVM/MLIR 19 (Ubuntu packages): `mlir-opt-19`,
  `mlir-translate-19`, `clang-19`, `llc-19`.
- **Measurement:** `harness/harness.c`. Page-aligned f32 matrices, inputs in
  [0, 1). Median of 20 runs after 5 warm-ups (fewer for large shapes), with
  IQR. Every run is checked against a double-precision reference matmul
  (max relative error must be ≤ 1e-4); every run below passed.

## Kernel design (current)

`scripts/run.sh M K N Mt Nt Kt` builds and times one kernel:

1. **Cache tile** (Mt, Nt, Kt) with `transform.structured.tile_using_for`.
   This is the decision the model will make.
2. **Register tile** 8 × 32 × 1 inside it, vectorized
   (`transform.structured.vectorize`). The C block is hoisted out of the
   k loop (`hoist_redundant_vector_transfers`), so it stays in 16 zmm
   registers across the whole k loop.
3. Contraction lowered to outer products, then to LLVM; compiled with
   `clang-19 -O3` then `llc-19 --fp-contract=off`.

Constraints: every tile must divide its dimension (no partial tiles yet);
Mt must be a multiple of 8 and Nt a multiple of 32.

## Findings

### 1. Without a register tile, tile size changes code generation, not just cache behaviour

With MLIR's default loop order (i, j, k: k innermost), the inner loop is a
floating-point reduction, which clang will not vectorize without
`-ffast-math`. Small tiles were vectorized anyway (likely because the short
k loop was fully unrolled); 64 and above were not.

| Tile (1024³, ijk) | GFLOP/s |
|---|---|
| none | 0.59 |
| 16³ | 22.4 |
| 32³ | 25.6 |
| 64³ | 1.1 |
| 128³ | 1.1 |

Source: `results/sanity_1024.csv`, `results/order_1024.csv`.

perf for 64³ vs 32³: 10.8× more instructions for the same arithmetic, and
clang's remarks confirm the 64³ loop was not vectorized ("cannot prove it is
safe to reorder floating-point operations"). dTLB misses were negligible in
both, ruling out the TLB.

Putting j innermost (i, k, j) fixed vectorization but introduced a new
problem: with short tiles, each k step stores a row of C and reloads it on the
next step, so the core waits on its own stores.

| Tile (1024³, ikj) | GFLOP/s |
|---|---|
| none | 62.2 |
| 16³ | 7.5 |
| 32³ | 6.6 |
| 64³ | 38.0 |
| 128³ | 53.5 |

Source: `results/order_1024.csv`.

**Consequence:** a fixed, explicitly vectorized register tile is needed so
that every cache tile size uses the same inner kernel. Otherwise a sweep
measures compiler heuristics, not cache behaviour.

### 2. Fusing multiply + add into FMA is slower on this core

| Shape and tile | separate mul + add | FMA |
|---|---|---|
| 256³, 64×64×32 | 135.4 | 75.0 |
| 1024³, 64×128×64 | 64.4 | 61.4 |

(Compiled through the same `clang → llc` path, differing only in
`--fp-contract`; terminal output, not saved to CSV.) Likely cause: Zen 5 runs
floating-point adds and multiplies on separate pipes, so unfused code uses
more of the hardware. The kernel therefore uses separate multiply and add.

### 3. Power-of-two dimensions are the largest single effect

Rows of a power-of-two-wide f32 matrix are a multiple of 4 KiB apart, so the
same column in every row maps to the same L1 set (and to only a few L2 sets).

| Comparison | Power of two | Padded | Speedup |
|---|---|---|---|
| ijk kernel, 32³ tile | 1024: 25.6 | 1088: 70.1 | 2.7× |
| reg kernel, best tile tried | 1024: 70.6 | 1088: 134.6 | 1.9× |
| reg kernel, best tile tried | 2048: 62.7 | 2176: 123.5 | 2.0× |

Sources: `results/reg_1024.csv`, `results/reg_1088.csv`, `results/reg_large.csv`.

At 1024, small Kt helped somewhat (best: 128×256×8 at 70.6, vs 65.8 for the
best Kt ≥ 32), consistent with the register kernel's B strip
(Kt rows × 32 columns) thrashing 12-way L1 sets once Kt > 12. Counters
(finding 15) confirm about 2× the L1 misses on power-of-two shapes, but do
not show misses rising with Kt.

### 4. When the data fits in cache, cache tile size barely matters

At 1088³ (all data fits in L3; B fits in L2), every tile was within 10% and
no cache tile was fastest:

| Tile (1088³) | GFLOP/s |
|---|---|
| none | 134.6 |
| 64×64×64 | 133.1 |
| 32×32×32 | 131.6 |
| 64×64×32 | 130.4 |
| 32×64×16 | 123.3 |
| 64×64×8 | 121.7 |

The register kernel does 512 flops per 160 bytes of A and B, so it is
limited by arithmetic, not memory bandwidth, whenever B streams from L2.
135 GFLOP/s is an estimated 85–90% of one core's peak for unfused 512-bit
code (peak estimated, not measured).

### 5. For large matrices, cache tile size matters a lot, at the L2 level

| Tile | 2048³ | 2176³ |
|---|---|---|
| none | 50.6 | 61.0 |
| 64×64×64 | 59.5 | 108.8 |
| 64×128×128 | 60.8 | 115.1 |
| 128×64×128 | 61.1 | 121.4 |
| 128×128×128 | **62.7** | **123.5** |

Source: `results/reg_large.csv`.

At 2176 the best tile is 2.0× faster than no cache tiling. Its working set
(3 × 64 KiB = 192 KiB) is far larger than L1 (48 KiB) but well inside L2
(1 MiB): the tile that matters keeps a block of B in **L2**, as in the
Goto/BLIS design. Larger tiles (256) could not be tested at 2176 because
256 does not divide it.

## Implications for the model

- Target **L2** for the capacity check and traffic formula (1 MiB,
  16 ways, 1024 sets), not L1. The register tile already handles L1.
- The conflict check is needed at both levels: L2 for the cache tile's
  blocks, L1 for the register kernel's B strip (Kt × 32).
- Shapes whose data fits in L3 are flat for every strategy. Keep a few as
  controls (the model should predict that tiling barely matters) and weight
  the benchmark set toward large shapes, with non-power-of-two partners.
- This moves part of the proposal's 125% goal (two-level tiling) into the
  core plan; raise it at the week 3 check-in.

## Open questions from week 1 (status)

1. **Partial tiles** (masked vectorization): deferred; shapes chosen to tile
   evenly. Needed for PolyBench.
2. **Confirm with counters:** done in week 5 (finding 15). Partly
   confirmed: power-of-two shapes have 2× the L1 misses, but miss counts
   do not rise with Kt.
3. **Larger shapes:** done (3072³, 4096³ and non-square 4096-wide shapes in
   the sweep).
4. **Shape list, candidate generator, sweep driver:** done (week 2).

## Week 2 results

### 6. Full sweep: tile choice matters on large shapes; L2-fit is a strong baseline

Sweep: 12 shapes, 1967 candidates (Mt multiple of 8, Nt of 32, tiles divide
the shape, working set ≤ 1 MiB), all passing. Full tables:
`results/analysis.md`; raw data: `results/sweep.csv`.

- Best tile vs no cache tile: 1.3–2.8× on large shapes (2.0× at 2176³,
  2.8× at 2304³, 2.5× at 2560³); 1.02–1.04× on the true controls.
- Baseline geometric-mean regret vs the best measured tile:
  no cache tile 56%, fixed 32³ 32%, fixed 64³ 18%, L1-fit 18%, **L2-fit 8%**.
- Every conflict-affected shape (2048³, 4096³, 3072³, both 4096-wide
  non-square shapes, 128×768×3072) is fastest with **Kt = 8**. Square
  baselines cannot pick that, which is where L2-fit loses (up to 38%).
- 128×768×3072 was labelled a control but behaves like a conflict shape:
  B's rows are 3072 floats = 12 KiB apart, a multiple of 4 KiB. Regrouped
  as `conflict` in `shapes.txt`.
- At 2176³, Mt matters much more than Nt (heatmap at Kt = 128:
  Mt 8 → 128 doubles GFLOP/s; Nt barely changes it).
- Unexplained anomaly: 2176³ with tile 16×64×128 runs at 47 GFLOP/s
  (reproduced) vs 85–87 for 16×32×128 and 16×128×128. Not near any
  strategy's pick; cause not investigated. Week 5 found the same pattern on
  2304³ (16×64×32 at 53 vs 81–85 for its neighbours; finding 16).

### 7. Model prototype beats every baseline: 2% geometric-mean regret

`scripts/model.py` picks one tile per shape from the model alone, then looks
up its measured runtime. Output: `results/model_eval.md`.

| Strategy | Geo-mean regret | Worst shape |
|---|---|---|
| L1-fit (square) | 18% | 50% |
| L2-fit (square) | 8% | 38% |
| v1: capacity (α = 0.75 of L2) + traffic Q | 6% | 14% |
| v2: + exact L1 conflict check | 3% | 9% |
| **v2b: + prefer largest Kt on ties** | **2%** | **7%** |
| v3: v2 + L2 conflict check | 3% | 9% |

- **The L1 conflict check is where the model wins.** It checks the register
  kernel's strips (A: 8 × Kt, B: Kt × 32) separately and rejects a tile if
  any L1 set would hold more lines than its 12 ways. On every conflict shape
  it allows only Kt = 8, matching the measured best (0% regret on those).
- **The limit was not tuned.** Slack 1.0 (exactly the number of ways) is
  the physically motivated value; slack 1.34 or 1.5 let Kt = 16 through and
  fall back to v1's 6%.
- **Kt cancels out of the traffic formula** (apart from line rounding), so
  the formula alone cannot choose Kt; ties decide it. v2b breaks ties toward
  the largest allowed Kt, because the register kernel loads and stores its
  C block once per k block. This fixed 2176³ (9% → 3%) and 2304³
  (6% → 1%) and made no shape worse.
- **The L2 conflict check does not help** (v3), consistent with L2 set bits
  depending on physical page placement. Kept as an ablation only.
- **Traffic ranks tiles well where tiling matters:** Spearman ρ between
  predicted traffic and runtime is 0.75–0.93 on the large shapes, and weak
  on the controls, where all tiles are within a few percent.

**Caveat:** v2b's tie-break was chosen after seeing v2's misses. It is a
single mechanism-based rule, not a tuned number, but it still needs a
held-out test: new shapes (e.g. 2432³, 2816³, 1536³, 5120×1024×5120),
swept and evaluated with the model unchanged.

### 8. Where the optimum lands: L2, not L1

Working set of each shape's best measured tile, 4 × (Mt·Kt + Kt·Nt + Mt·Nt)
bytes (from `results/analysis.md`):

| Shape | Group | Best tile | Working set | Fits in | % of L2 |
|---|---|---|---|---|---|
| 512×512×512 | control | 128×256×512 | 896 KiB | L2 | 88% |
| 1088×1088×1088 | control | 16×32×64 | 14 KiB | L1 | 1% |
| 128×768×3072 | conflict | 128×512×8 | 276 KiB | L2 | 27% |
| 128×3072×768 | control | 128×256×64 | 224 KiB | L2 | 22% |
| 2048×2048×2048 | pow2 | 256×512×8 | 536 KiB | L2 | 52% |
| 4096×4096×4096 | pow2 | 64×512×8 | 146 KiB | L2 | 14% |
| 3072×3072×3072 | conflict | 256×512×8 | 536 KiB | L2 | 52% |
| 2176×2176×2176 | noconflict | 128×128×128 | 192 KiB | L2 | 19% |
| 2304×2304×2304 | noconflict | 256×256×64 | 384 KiB | L2 | 38% |
| 2560×2560×2560 | noconflict | 256×512×32 | 608 KiB | L2 | 59% |
| 4096×1024×4096 | nonsquare | 256×512×8 | 536 KiB | L2 | 52% |
| 1024×4096×4096 | nonsquare | 256×512×8 | 536 KiB | L2 | 52% |

- **11 of 12 best tiles are too big for L1 (48 KiB) and fit in L2**
  (146–896 KiB). The one exception, 1088³, is a control shape where every
  tile is within 29% and the cache tile barely matters.
- With a register tile, L1 is handled by the inner kernel; the cache tile
  that matters keeps a block of B in **L2**, as in the Goto/BLIS design.
- The search space capped working sets at 1 MiB, but only the flat control
  512³ comes close (88%), so the cap did not constrain the result. Most best
  tiles use 14–59% of L2: filling L2 is not the goal, which matches the
  model's α = 0.75 headroom.

## Week 3 results

### 9. The compiler pass picks and applies the tile end to end

`tile-opt --select-tile-sizes` (out-of-tree MLIR 19 tool, `pass/`) runs the
v2b model in C++ (`pass/TileSizeModel.cpp`) on each static f32
`linalg.matmul`. Without options it records its pick as
`tile_sizes_selected`; with `apply=true` it cache-tiles the op
(`scf::tileUsingSCF`). `scripts/run.sh M K N auto` then adds the register
tile, vectorizes and lowers as before.

Verification:

- **C++ port = Python prototype:** identical picks on the 12 benchmark
  shapes and 3000 random shapes (`scripts/check_model_port.sh`).
- **Regression tests** (`scripts/test_pass.sh`, 4 tests): expected picks
  (generated from the prototype), skipped ops (f64, dynamic, no valid tile)
  with and without `apply=true`, and the loop structure after tiling.
- **End to end** (`scripts/check_auto.py`, `results/auto_check.md`): on all
  12 shapes the pass picked the prototype's tile, every kernel passed the
  correctness check, and speed matched the sweep's measurement of the same
  tile (ratio 0.97–1.04).

| Shape | Group | Pass picked | GFLOP/s (auto) | Same tile in sweep | Regret vs best |
|---|---|---|---|---|---|
| 512×512×512 | control | 256×512×16 | 126.8 | 124.9 | 5% |
| 1088×1088×1088 | control | 64×64×64 | 134.4 | 129.2 | 1% |
| 128×768×3072 | conflict | 128×512×8 | 74.7 | 74.7 | 0% |
| 128×3072×768 | control | 128×256×32 | 128.8 | 128.2 | 0% |
| 2048×2048×2048 | pow2 | 256×512×8 | 69.4 | 69.3 | 0% |
| 4096×4096×4096 | pow2 | 256×512×8 | 53.6 | 54.3 | 3% |
| 3072×3072×3072 | conflict | 256×512×8 | 70.2 | 70.0 | 0% |
| 2176×2176×2176 | noconflict | 128×128×64 | 120.7 | 119.8 | 2% |
| 2304×2304×2304 | noconflict | 256×256×32 | 124.2 | 122.8 | 0% |
| 2560×2560×2560 | noconflict | 256×512×16 | 114.6 | 112.6 | −1% |
| 4096×1024×4096 | nonsquare | 256×512×8 | 55.3 | 57.0 | 3% |
| 1024×4096×4096 | nonsquare | 256×512×8 | 56.3 | 55.4 | −2% |

Regret here is the fresh `auto` runtime vs the fastest tile in the sweep:
about **1% geometric mean, 5% worst**, consistent with the prototype's 2%.

**Measurement noise:** several regrets are slightly negative (down to −2%):
the `auto` run beat the sweep's best on a different day. Run-to-run noise
is therefore about ±3%, and regret differences smaller than that are not
meaningful.

## Changes from the proposal (to declare at the check-in)

| Proposal | Now | Why |
|---|---|---|
| Model targets L1 (capacity + traffic in L1) | Capacity and traffic in L2, plus an exact L1 conflict check on the register kernel's strips | Finding 8: best tiles fit in L2, not L1. Finding 7: the L1 conflict check is what beats the baselines |
| Single-level tiling | Cache tile (chosen by the model) + fixed 8×32×1 register tile, vectorized, C kept in registers | Finding 1: without it, tile size changed code generation (6.6 vs 53.5 GFLOP/s), swamping cache effects |
| Vector-fit constraint | Built in: Mt a multiple of 8, Nt of 32 (the register tile) | Same as above |
| PolyBench `gemm` (MEDIUM/LARGE/EXTRALARGE) | Deferred | Needs partial tiles (masked vectorization); shapes chosen to tile evenly instead |
| ML shapes incl. 128×768×768 and 1×4096×4096 | 128×768×3072 and 128×3072×768 kept; the other two dropped | M = 1 cannot use an 8-row register tile; more large and conflict shapes added instead |
| Square 256–2048 | 512, 1088, 2048, 4096, plus 2176, 2304, 2560, 3072 | Shapes that fit in cache are flat for every tile; large and padded shapes show the effects |
| — | Added an L2-fit baseline | The strongest simple rule (8% regret); the honest bar for the model |
| Conflict check in week 4 | Done in week 3 | Ahead of schedule |

## Week 4 results

### 10. Held-out test: the model generalizes (1% regret on unseen shapes)

The model was frozen (`git tag model-frozen`) before five new shapes were
chosen and swept (`scripts/shapes_heldout.txt`, `results/sweep_heldout.csv`,
772 candidates, all passing). The model was then scored unchanged
(`SET=heldout scripts/model.py` → `results/model_eval_heldout.md`).

| Shape | Group | Best measured | L2-fit | CM-L1 | CM-L2 | v2 | **v2b** |
|---|---|---|---|---|---|---|---|
| 2432×2432×2432 | noconflict | 128×128×128 | 0% | 15% | 0% | 11% | **2%** |
| 2816×2816×2816 | noconflict | 256×256×256 | 0% | 10% | 0% | 7% | **2%** |
| 3328×3328×3328 | noconflict | 256×256×256 | 0% | 11% | 0% | 8% | **2%** |
| 1536×1536×1536 | partial (rows 6 KiB) | 256×512×32 | 3% | 3% | 1% | 1% | **1%** |
| 5120×1024×5120 | conflict (rows 20 KiB) | 256×512×8 | 34% | 0% | 24% | 0% | **0%** |
| **geometric mean** | | | 7% | 8% | 5% | 5% | **1%** |

- **The largest-Kt tie-break holds up on unseen data.** It was the one rule
  chosen after seeing results, so it was the riskiest; on all three new
  no-conflict shapes it cuts regret from 7–11% (v2) to 2% (v2b).
- **The conflict check generalizes:** on the new 20 KiB-stride shape the
  model again picks Kt = 8 and matches the best tile (L2-fit: 34%).
- **The new in-between case works:** 1536³ (rows 6 KiB apart) gets 1%.
- **Caveat:** on no-conflict shapes, L2-fit and CM-L2 score 0% and the model
  2%. That is within the ±3% noise, so it is a tie: the model's advantage
  comes from conflict shapes. The L1 check is slightly too strict there
  (best Kt 128–256, allowed ≤ 32–64), costing about 2%.
- Traffic still ranks tiles well (Spearman ρ 0.81–0.91), except on 1536³
  (0.63).

**End to end** (`SET=heldout scripts/check_auto.py`,
`results/auto_check_heldout.md`): on all five shapes the pass picked the
prototype's tile, every kernel passed the correctness check, speed matched
the sweep (ratio 0.99–1.00), and regret was 1–3%.

### 11. Coleman–McKinley baseline: strong, but each version fails one kind of shape

`scripts/coleman_mckinley.py` implements their Tile Size Selection (TSS)
algorithm (PLDI 1995, Figures 4–5). Adaptations to this setting:

1. **Which tile:** TSS sizes one 2-D tile of the array reused across the
   tile loop. Here that is B's Kt × Nt block (reused across the cache
   tile's Mt rows): TSS's column size (contiguous run) → Nt, its rows → Kt,
   leading dimension → N, row bound → K.
2. **Mt:** the paper does not tile the reuse loop; Mt = the largest swept
   value dividing M (the closest to untiled that was measured).
3. **Associativity:** ignored, as in the paper (cache size = the full
   size). Evaluated targeting L1 (**CM-L1**) and L2 (**CM-L2**).
4. **Grid:** TSS's tile is rounded down to the nearest swept tile (a
   sub-tile of an interference-free tile stays interference-free), and up
   to Kt = 8 where TSS wants fewer rows (6 or 3 on power-of-two shapes).
5. **Row count:** exact simulation of the paper's quantity (most rows
   without self-interference). The analytic Figure 4 formula, reconstructed
   from a partly illegible figure, matches the paper's worked example
   (24 × 41) and 70% of the inputs TSS uses, but over-counts on the rest
   (`--selftest`).
6. **Pseudocode vs text:** read literally, Figure 5 never replaces an
   initial tile that does not fit; the text says a later fitting tile is
   used. The implementation follows the text.

Results (original 12 shapes, `results/model_eval.md`): CM-L1 3% geometric
mean, worst 14%; CM-L2 7%, worst 32%.

- **CM-L1 is the strongest baseline.** TSS is conflict-aware, so at L1 it
  also picks Kt = 8 on every conflict shape (0% regret there, like the
  model).
- **CM-L1 keeps Kt small even without conflicts** (Kt = 8–16), losing
  9–15% on 2176³, 2304³ and the held-out no-conflict shapes. It behaves
  almost exactly like v2 (the model without the tie-break).
- **CM-L2 is the mirror image:** right on no-conflict shapes, but large Kt
  on conflict shapes (24–32% regret).

### 12. Summary over all 17 shapes

| Strategy | Original 12 | Held-out 5 | **All 17** | Worst shape |
|---|---|---|---|---|
| L1-fit (square) | 18% | 25% | 20% | 50% |
| L2-fit (square) | 8% | 7% | 8% | 38% |
| Coleman–McKinley, L2 | 7% | 5% | 6% | 32% |
| Coleman–McKinley, L1 | 3% | 8% | 5% | 15% |
| Model: capacity + traffic (v1) | 6% | 8% | 7% | 14% |
| Model: + L1 conflict check (v2) | 3% | 5% | 4% | 11% |
| **Model: + largest-Kt tie-break (v2b, in the pass)** | **2%** | **1%** | **1.5%** | **7%** |

How to state it: conflict awareness (shared by TSS and the model) is what
beats the square rules; the model's largest-Kt tie-break is what beats TSS,
by avoiding small-Kt losses where there are no conflicts. The average gap to
CM-L1 (1.5% vs 5% over 17 shapes) is modest; the worst-case gap (7% vs 15%)
and the per-shape gaps on no-conflict shapes (1–3% vs 9–15%) are well beyond
the ±3% noise.

## Week 5 results

### 13. Figures for the report

`scripts/plots.py` reads `results/sweep.csv` and `results/sweep_heldout.csv`
and writes `results/figures/fig{1..5}_*.pdf` (and `.png`):

1. **Regret by shape** (`fig1_regret_by_shape`): model, CM-L1, CM-L2 and
   L2-fit on all 17 shapes; held-out shapes below a divider; the ±3% noise
   band shaded. Shows each baseline failing one kind of shape: CM-L1 the
   no-conflict shapes (10–15%), CM-L2 and L2-fit the conflict group
   (24–38%). The model stays within 3% on everything except the
   flat controls (512³ 7%, 1088³ 5%).
2. **Model accuracy** (`fig2_model_accuracy`): predicted traffic Q vs
   measured runtime for every tile of 2048³, 2304³ and 4096×1024×4096;
   tiles the capacity or conflict check rejects marked. Spearman ρ =
   0.86, 0.90, 0.75. Points stack in vertical columns because Kt cancels
   out of Q: each column is one Mt × Nt at several Kt.
3. **Search landscape** (`fig3_landscape`): GFLOP/s over Mt × Nt at the
   model's Kt, for 2048³ and 2304³. On 2048³ the pick is the fastest tile.
   On 2304³ the pick (256×256×32) has the fastest tile's Mt × Nt; only Kt
   differs (best 256×256×64, 1.2% faster).
4. **Ablation** (`fig4_ablation`): geometric-mean and worst regret, 17
   shapes. Each model rule helps: 6.5% → 3.5% → 1.5% (worst 14% → 11% →
   7%); baselines 4.6–19.8%.
5. **Kt sensitivity** (`fig5_kt_sensitivity`, extra): best speed at each
   Kt ÷ best overall. Three distinct behaviours: the conflict group loses
   about 25% above Kt = 8; pow2 and nonsquare lose only 2–8%; no-conflict
   shapes lose 9–13% at Kt = 8 and peak at Kt ≥ 32.

### 14. Cost: microseconds to choose instead of hours to search

`scripts/metrics.sh` → `results/metrics.md`, `results/metrics_raw.csv`.

- **Selection time:** 14–137 µs per matmul (1.7 ms for all 17 shapes),
  from `--mlir-timing`, one thread, 200 copies per module. It grows with
  the number of candidate tiles (33 candidates: 14 µs; 203: about 132 µs),
  roughly 0.4–0.7 µs per candidate; the exact cost also depends on the
  shape, through the conflict check. A whole `tile-opt` call on one matmul
  takes about 11 ms (start-up and parsing), so selection is about 1% of it.
- **Exhaustive search:** at least 4.0 h for the 17 shapes (25 s to 74 min
  per shape). Estimated from the sweep CSVs as candidates × 0.26 s build
  overhead (measured) + the timed runs; it excludes the harness's
  correctness check, so it is a lower bound.
- **Trade-off:** 5×10⁵ to 3×10⁷ times cheaper than the sweep, for 1.5%
  geometric-mean regret (7% worst).
- **Code size:** cache tiling adds 112–160 bytes of kernel code (`.text`
  of `mm.o`: 823–839 → 935–983 bytes, +14–19%); the kernel stays under
  1 KB.

### 15. Hardware counters: conflicts confirmed in part

`scripts/counters.sh` → `results/counters.csv`. perf, user space only,
whole harness run (setup and check included, so per-FLOP numbers are
approximate; compare rows of the same shape). L2 events are AMD's
`l2_cache_req_stat.dc_access_in_l2` and `.ls_rd_blk_c` (demand reads
that miss L2).

| Experiment | Shape | Tile | GFLOP/s | IPC | L1 miss/kFLOP | L2 miss/kFLOP |
|---|---|---|---|---|---|---|
| A | 2048³ | 128×128×8 | 59.7 | 1.39 | 24.2 | 0.37 |
| A | 2048³ | 128×128×16 | 60.9 | 1.39 | 18.9 | 0.59 |
| A | 2048³ | 128×128×64 | 61.8 | 1.37 | 15.7 | 0.39 |
| A | 2176³ | 128×128×8 | 107.7 | 1.89 | 12.9 | 0.55 |
| A | 2176³ | 128×128×16 | 112.5 | 1.86 | 9.2 | 0.49 |
| A | 2176³ | 128×128×64 | 119.8 | 1.88 | 8.3 | 0.47 |
| B | 2048³ | 256×32×8 | 29.0 | 0.81 | 56.6 | 0.59 |
| B | 2048³ | 128×32×8 | 29.0 | 0.80 | 56.6 | 0.56 |
| B | 2048³ | 8×32×8 | 49.7 | 1.19 | 15.6 | 0.47 |
| B | 2048³ | 256×512×8 | 69.9 | 1.56 | 18.3 | 0.58 |
| B | 2176³ | 128×32×8 | 99.0 | 1.80 | 13.7 | 0.65 |
| C | 3072³ | 256×512×8 | 70.2 | 1.33 | 21.7 | 0.51 |
| C | 3072³ | 256×512×16 | 62.3 | 1.20 | 20.7 | 0.41 |
| C | 3072³ | 256×512×64 | 55.5 | 1.11 | 20.4 | 0.37 |

- **Power-of-two rows double L1 misses (confirmed).** With the same tile,
  2048³ has about 2× the L1 misses of 2176³ at every Kt, and lower IPC
  (1.39 vs 1.88). This is the cause of finding 3's 2× gap.
- **Working sets fit in L2 (confirmed).** On every tile, L2 accesses ≈ L1
  misses and demand L2 misses stay at 0.4–0.65 per kFLOP: nearly every L1
  miss hits in L2, as the 0.75 × L2 capacity rule intends. (Hardware
  prefetches are not counted.)
- **Narrow tiles (Nt = 32) on 2048³ are an L1 conflict the model does not
  check.** 128×32×8 runs at 29 GFLOP/s on 2048³ with 3.6× the L1 misses,
  but at 99 GFLOP/s with normal misses on 2176³: the slowdown needs
  power-of-two rows. The model's L1 check looks only at the A and B strips
  separately, so this conflict (likely between arrays, e.g. the B strip
  and the C block) is not modelled. Harmless here: Q ranks these tiles
  poorly and the model never picks them. Experiment B also reproduced the
  sweep's 29 GFLOP/s for these tiles.
- **The Kt effect on the conflict group is real, but its mechanism is not
  confirmed.** On 3072³, Kt = 8 → 64 costs 21% (70 → 55 GFLOP/s, matching
  fig 5) and IPC falls (1.33 → 1.11), but L1 and L2 miss counts stay flat.
  The predicted rise in L1 misses above Kt = 12 is not seen. A plausible
  explanation (hypothesis): a larger Kt removes C-block reloads
  (streaming, hidden by prefetch; on 2176³ L1 misses fall 12.9 → 8.3 with
  Kt) while adding B-strip conflict misses inside the inner loop, which
  stall it. Same count, higher cost. Separating miss types would need
  per-instruction sampling (AMD IBS).
- On 2048³ with a 128×128 tile, Kt barely matters (60–62 GFLOP/s),
  consistent with fig 5 (pow2 shapes lose only 2–8% with Kt).

**How to state it:** the Kt ≤ ways rule is validated by measurement
(finding 12: 6.5% → 3.5% regret; experiment C: −21% at Kt = 64), and the
counters confirm that power-of-two rows double L1 misses. They do not
confirm the specific mechanism by which larger Kt hurts on conflict shapes.

### 16. Rechecked sweep cells: noise is one-sided

`scripts/recheck.sh` → `results/recheck.csv`: seven tiles on 2304³
(Kt = 32), three rounds each, interleaved.

| Tile | Sweep | Reruns (min–max) | Verdict |
|---|---|---|---|
| 16×64×32 | 52.9 | 50.1–52.8 | real dip |
| 16×32×32 | 80.8 | 75.8–81.1 | holds |
| 16×128×32 | 84.7 | 83.7–85.2 | holds |
| 32×64×32 | 75.5 | 82.0–85.3 | sweep 11% low |
| 64×64×32 | 91.9 | 98.1–99.0 | sweep 7% low |
| 16×256×32 | 73.8 | 72.3–74.6 | real dip |
| 256×256×32 (model's pick) | 122.8 | 121.7–124.2 | holds |

- **Two of three dips are real:** some small-Mt tiles on 2304³ run 30–40%
  below their neighbours, without power-of-two rows. The same pattern
  (Mt = 16, Nt = 64) appeared on 2176³ in week 2 (finding 6). Cause not
  identified; the model never picks these tiles.
- **Two sweep cells were 7–11% low**, beyond the ±3% spread of repeated
  runs (1–7% here): occasional interference during the sweep. Both errors
  made a tile look **slower**, never faster. Interference only slows runs,
  so it cannot create a false best tile.
- **The model's pick reproduced within 1%**, so 2304³'s regret stands.

**How to state it:** "We reran seven tiles on 2304³ three times each. Five
sweep values fall within the rerun range; two were 7–11% low, from
interference during the sweep. Noise in single measurements is one-sided,
so it cannot create a false best tile, and the model's pick reproduced
within 1%."

### Limitations to state in the report

- **Unmodelled conflicts:** narrow (Nt = 32) tiles on power-of-two shapes
  and some small-Mt tiles on 2304³ and 2176³ are 30–60% slower than the
  model's L1 check can explain. None is picked, because Q ranks them
  poorly.
- **The Kt mechanism is not confirmed by counters** (finding 15).
- **The L1 check is slightly too strict on no-conflict shapes** (about 2%
  regret, within noise; finding 10).
- **Single-run sweep cells** can be up to about 11% slow (finding 16).
- **No partial tiles**, so no PolyBench; one machine only.

## Remaining work

| Week | Work | Status |
|---|---|---|
| 4 | Coleman–McKinley baseline | Done (finding 11) |
| 4 | Held-out shapes | Done (finding 10) |
| 5 | Four plots (plus Kt sensitivity) | Done (finding 13) |
| 5 | Remaining metrics: pass compile time, kernel code size | Done (finding 14) |
| 5 | Hardware counters to confirm the conflict explanation | Done; partly confirmed (finding 15) |
| 5 | Recheck odd sweep cells | Done (finding 16) |
| 6 | Stretch: second machine, two-level (L1 + L2) cache tiles, or partial tiles / PolyBench | Optional |
| 7 | Final report and reproducible artifact | To do |
