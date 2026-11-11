# Results notes

Running log of findings for the EECE 578A project (cache-model-driven tile-size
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
(Kt rows × 32 columns) thrashing 12-way L1 sets once Kt > 12. Not yet
confirmed with counters.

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

## Open questions and next steps

1. **Partial tiles:** support tiles that do not divide the dimension (masked
   vectorization), needed for 256-wide tiles at 2176 and for PolyBench shapes.
2. **Confirm with counters:** L1/L2 misses for the 1024 Kt effect and for
   2176 tiled vs untiled.
3. **Larger shapes:** 3072/4096 and non-power-of-two partners, where B no
   longer fits in L3.
4. Shape list, candidate generator and sweep driver (week 2 tasks 2–5).
