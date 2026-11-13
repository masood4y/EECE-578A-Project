# End-to-end check: `run.sh M K N auto`

The compiler pass (tile-opt --select-tile-sizes=apply=true) picks and applies the cache tile. *Same tile in sweep* is the sweep's measurement of the tile the pass picked; regret is against the fastest tile in the sweep.

| Shape | Group | Pass picked | Same as prototype | Correct | GFLOP/s (auto) | GFLOP/s (same tile in sweep) | Ratio | Regret vs best |
|---|---|---|---|---|---|---|---|---|
| 512×512×512 | control | 256×512×16 | yes | PASS | 126.8 | 124.9 | 1.02 | 5% |
| 1088×1088×1088 | control | 64×64×64 | yes | PASS | 134.4 | 129.2 | 1.04 | 1% |
| 128×768×3072 | conflict | 128×512×8 | yes | PASS | 74.7 | 74.7 | 1.00 | 0% |
| 128×3072×768 | control | 128×256×32 | yes | PASS | 128.8 | 128.2 | 1.01 | 0% |
| 2048×2048×2048 | pow2 | 256×512×8 | yes | PASS | 69.4 | 69.3 | 1.00 | -0% |
| 4096×4096×4096 | pow2 | 256×512×8 | yes | PASS | 53.6 | 54.3 | 0.99 | 3% |
| 3072×3072×3072 | conflict | 256×512×8 | yes | PASS | 70.2 | 70.0 | 1.00 | -0% |
| 2176×2176×2176 | noconflict | 128×128×64 | yes | PASS | 120.7 | 119.8 | 1.01 | 2% |
| 2304×2304×2304 | noconflict | 256×256×32 | yes | PASS | 124.2 | 122.8 | 1.01 | 0% |
| 2560×2560×2560 | noconflict | 256×512×16 | yes | PASS | 114.6 | 112.6 | 1.02 | -1% |
| 4096×1024×4096 | nonsquare | 256×512×8 | yes | PASS | 55.3 | 57.0 | 0.97 | 3% |
| 1024×4096×4096 | nonsquare | 256×512×8 | yes | PASS | 56.3 | 55.4 | 1.02 | -2% |

Ratio = auto GFLOP/s ÷ sweep GFLOP/s for the same tile; ⚠ marks a different pick, a failed correctness check, or a ratio outside 1 ± 0.10.

**All shapes OK.**
