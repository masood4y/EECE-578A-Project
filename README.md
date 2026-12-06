# Choosing matmul tile sizes with a cache model in MLIR

EECE 578A course project. An MLIR pass, `--select-tile-sizes`, picks the cache
tile (Mt, Nt, Kt) for each `linalg.matmul` from an analytical cache model, and can
apply it. Each pick is checked against the best tile found by an exhaustive sweep
on the same machine.

**Main result** (report Table 4 and Figure 3, 17 shapes): the model's tile is
**1.5%** slower than the best measured tile (geometric mean, worst 7%). For
comparison, our Coleman–McKinley reimplementation is 4.6% slower (worst 15%) and
the largest square tile that fits in L2 is 7.6% slower (worst 38%). On the 5
held-out shapes, chosen after the model was frozen, the model is 1% slower. A
pick takes 14–137 µs. The exhaustive sweep took about 4 hours.

## Requirements

Tested on Ubuntu with the LLVM/MLIR **19.1.7** packages:

| Need | Ubuntu package | Used for |
|---|---|---|
| `libmlir-19-dev` | `libmlir-19-dev` | building the pass (`MLIRConfig.cmake`) |
| `mlir-opt-19`, `mlir-translate-19` | `mlir-19-tools` | kernel pipeline in `run.sh` |
| `clang-19`, `llc-19` | `clang-19`, `llvm-19` | compiling kernels and the pass |
| `FileCheck-19` | `llvm-19-tools` (or `pip install filecheck`) | regression tests |
| CMake ≥ 3.20, Ninja (optional) | `cmake`, `ninja-build` | build |
| Python 3 + matplotlib | `python3-matplotlib` | analysis and figures |
| `perf` (optional) | `linux-tools-$(uname -r)` | cache-miss counters only |

If MLIR is installed somewhere else, set `MLIR_DIR=/path/to/lib/cmake/mlir`
before you build.

## Quick start: rebuild the pass and regenerate the main result

None of these steps runs a benchmark, so they need no particular hardware. On
the development machine all of them together take under a minute.

```bash
scripts/build_pass.sh          # builds pass/build/bin/tile-opt and model-check
scripts/test_pass.sh           # FileCheck regression tests for the pass
scripts/check_model_port.sh    # C++ model == Python prototype on 3012 shapes
python3 scripts/plots.py       # report figures -> results/figures/
```

`plots.py` reads the committed raw measurements (`results/sweep.csv`,
`results/sweep_heldout.csv`) and recomputes every number. The main result is
`results/figures/fig4_ablation.pdf` (report Figure 3). It shows geometric-mean and
worst-case regret over all 17 shapes for each baseline and for the model as each
rule is added. Those are the numbers in report Table 4.

The tables behind it can be regenerated the same way, also without benchmarking:

```bash
python3 scripts/analyze.py                  # results/analysis.md, baselines.csv
SET=heldout python3 scripts/analyze.py      # ..._heldout versions
python3 scripts/model.py                    # results/model_eval.md
SET=heldout python3 scripts/model.py        # results/model_eval_heldout.md
```

`analyze.py` writes the no-cache-tile, fixed-tile and square-fit baselines.
`model.py` writes the Coleman–McKinley and model rows, plus model accuracy. In a
fresh clone, every `.md`, `.csv` and `.png` these scripts write comes out byte
for byte identical to the committed copy. The `.pdf` figures differ only in
their embedded creation date.

## Using the pass

```bash
pass/build/bin/tile-opt in.mlir --select-tile-sizes=remarks=true      # report picks
pass/build/bin/tile-opt in.mlir --select-tile-sizes=apply=true        # tile the matmuls
```

Without `apply`, the pass adds `tile_sizes_selected = array<i64: Mt, Nt, Kt>` to
each matmul. With `apply=true` it wraps a smaller matmul in three `scf.for`
loops. It handles static, row-major f32 memrefs and leaves anything else
unchanged with a warning (see `pass/test/skip.mlir`). The machine parameters are
pass options, with defaults for the development machine: `l1-bytes`, `l1-ways`,
`l2-bytes`, `l2-ways`, `line-bytes`, `reg-m`, `reg-n`, `alpha`, `l1-slack`.

`scripts/demo.sh` is the live demo from the presentation. `scripts/demo.sh M K N`
shows the pick for any shape and times it.

## Re-measuring (needs the benchmark machine or a similar one)

The measurements were taken on an **AMD Ryzen AI 5 340** laptop (Zen 5,
AVX-512). Each run is pinned to core 4 and uses the `performance` governor. The
caches are 48 KiB / 12-way L1d and 1 MiB / 16-way L2 (`results/cache_params.txt`).
The 8×32 register tile was sized for AVX-512. On a different CPU the absolute
GFLOP/s, the best tiles and possibly the model's picks will all change. To
evaluate the model on another machine, set the pass options to that machine's
caches and run the sweep again.

```bash
scripts/setup_bench.sh                     # governor, perf access, checks (sudo; redo after reboot)
scripts/run.sh 2048 2048 2048 256 512 8    # one kernel: build, check, time -> CSV line
scripts/run.sh 2048 2048 2048 auto         # same, with the pass choosing the tile
scripts/sweep.sh                           # exhaustive sweep, results/sweep.csv (3 h or more)
SET=heldout scripts/sweep.sh               # held-out shapes (1 h or more)
python3 scripts/check_auto.py              # pass end to end on every shape -> auto_check.md
SET=heldout python3 scripts/check_auto.py
```

`sweep.sh` appends to the CSV and skips runs already recorded, so you can stop
it and restart it. To start over, move the committed CSV aside first. Set
`CORE=n` to pin to a different core. Before timing, `harness/harness.c` runs the
kernel once and compares every element of C with a full double-precision
reference matmul (max relative error ≤ 1e-4), then records PASS or FAIL. This is
the only harness: every result in `results/` was checked this way, including the
largest shapes.

Supporting experiments:

| Script | What it measures | Output |
|---|---|---|
| `scripts/metrics.sh` | selection time, sweep cost, code size (~3 min) | `results/metrics.md` |
| `scripts/counters.sh` | L1/L2 misses for the conflict and narrow-tile cases (perf) | `results/counters.csv` |
| `scripts/recheck.sh` | reruns of suspicious sweep cells, to rule out noise | `results/recheck.csv` |

## Repository layout

```
pass/                 the compiler pass (out-of-tree MLIR build)
  TileSizeModel.*       the cache model in plain C++ (no MLIR)
  SelectTileSizes.*     --select-tile-sizes: runs the model, optionally tiles
  tile-opt.cpp          mlir-opt plus the pass
  model_check.cpp       prints the C++ model's picks (for check_model_port.sh)
  test/                 FileCheck tests
harness/harness.c     timing and correctness harness linked with each kernel
kernels/              week-1 example: a 1024³ matmul and a 32³ tiling transform script
scripts/
  run.sh                build + check + time one kernel (cache tile, 8x32 register tile)
  candidates.py         the candidate tiles for a shape
  sweep.sh              exhaustive sweep driver
  model.py              Python prototype of the model, all variants and baselines
  coleman_mckinley.py   Coleman–McKinley TSS (PLDI '95), adapted as a baseline
  analyze.py, plots.py  tables and figures from the sweep CSVs
  check_auto.py         end-to-end check of the pass against the sweep
  shapes.txt            the 12 design shapes
  shapes_heldout.txt    the 5 held-out shapes
results/              raw CSVs, generated tables (*.md), figures/, NOTES.md (lab log)
```

The git tag `model-frozen` marks the commit where the model was fixed, before
the held-out shapes were swept. `results/NOTES.md` is the running log of
findings, including why each part of the design exists.

## Limitations

- Only f32, static shapes, and tiles that divide each dimension exactly (no
  partial tiles). M must be a multiple of 8 and N a multiple of 32.
- The pass picks the cache tile only. The 8×32 register tile and the lowering
  are fixed in `run.sh`.
- One machine. The cache parameters are pass options, not read from the target.
