# End-to-end check: `run.sh M K N auto`

The compiler pass (tile-opt --select-tile-sizes=apply=true) picks and applies the cache tile. *Same tile in sweep* is the sweep's measurement of the tile the pass picked; regret is against the fastest tile in the sweep.

| Shape | Group | Pass picked | Same as prototype | Correct | GFLOP/s (auto) | GFLOP/s (same tile in sweep) | Ratio | Regret vs best |
|---|---|---|---|---|---|---|---|---|
| 2432×2432×2432 | noconflict | 128×128×64 | yes | PASS | 120.9 | 121.9 | 0.99 | 3% |
| 2816×2816×2816 | noconflict | 256×256×32 | yes | PASS | 122.3 | 122.8 | 1.00 | 2% |
| 3328×3328×3328 | noconflict | 256×256×32 | yes | PASS | 122.0 | 123.1 | 0.99 | 2% |
| 1536×1536×1536 | partial | 256×512×16 | yes | PASS | 112.9 | 114.2 | 0.99 | 3% |
| 5120×1024×5120 | conflict | 256×512×8 | yes | PASS | 70.5 | 71.5 | 0.99 | 1% |

Ratio = auto GFLOP/s ÷ sweep GFLOP/s for the same tile; ⚠ marks a different pick, a failed correctness check, or a ratio outside 1 ± 0.10.

**All shapes OK.**
