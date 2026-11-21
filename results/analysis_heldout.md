# Sweep analysis

Source: `results/sweep_heldout.csv` (772 passing runs, 0 failing).

## Coverage

| Shape | Group | Candidates | Passed | Missing |
|---|---|---|---|---|
| 2432×2432×2432 | noconflict | 76 | 76 | 0 |
| 2816×2816×2816 | noconflict | 145 | 145 | 0 |
| 3328×3328×3328 | noconflict | 145 | 145 | 0 |
| 1536×1536×1536 | partial | 203 | 203 | 0 |
| 5120×1024×5120 | conflict | 203 | 203 | 0 |

## Best tile per shape

Working set = 4 × (Mt·Kt + Kt·Nt + Mt·Nt) bytes for the best tile; *fits in* = the smallest cache level it fits (L1d 48 KiB, L2 1 MiB, L3 16 MiB). Candidates were limited to working sets ≤ 1 MiB.

| Shape | Group | Best tile | Best GFLOP/s | No cache tile | Best ÷ no tile | Best ÷ worst | Working set | Fits in | % of L2 |
|---|---|---|---|---|---|---|---|---|---|
| 2432×2432×2432 | noconflict | 128×128×128 | 124.1 | 50.9 | 2.44× | 3.13× | 192 KiB | L2 | 19% |
| 2816×2816×2816 | noconflict | 256×256×256 | 125.0 | 41.6 | 3.00× | 5.34× | 768 KiB | L2 | 75% |
| 3328×3328×3328 | noconflict | 256×256×256 | 125.1 | 42.1 | 2.97× | 3.47× | 768 KiB | L2 | 75% |
| 1536×1536×1536 | partial | 256×512×32 | 115.8 | 103.3 | 1.12× | 1.57× | 608 KiB | L2 | 59% |
| 5120×1024×5120 | conflict | 256×512×8 | 71.5 | 40.2 | 1.78× | 2.80× | 536 KiB | L2 | 52% |

Smallest cache the best tile fits in: 5 in L2 (of 5 shapes).

## Baseline regret

Regret = runtime ÷ best runtime − 1. 0% means the baseline picked the best tile.

| Shape | no cache tile | fixed 32^3 | fixed 64^3 | L1-fit (square) | L2-fit (square) |
|---|---|---|---|---|---|
| 2432×2432×2432 | 144% | 27% | 16% | 16% (64×64×64) | 0% (128×128×128) |
| 2816×2816×2816 | 200% | 44% | 25% | 25% (64×64×64) | 0% (256×256×256) |
| 3328×3328×3328 | 197% | 46% | 28% | 28% (64×64×64) | 0% (256×256×256) |
| 1536×1536×1536 | 12% | 15% | 11% | 11% (64×64×64) | 3% (256×256×256) |
| 5120×1024×5120 | 78% | 88% | 46% | 46% (64×64×64) | 34% (256×256×256) |
| **geometric mean** | **113%** | **42%** | **25%** | **25%** | **7%** |

Fixed tiles that do not divide a shape (or break the register-tile rules) are shown as –. L1-fit and L2-fit are the largest square candidate tiles whose working set fits in 48 KiB and 1 MiB.

### Heatmap: 2432×2432×2432, Kt = 128

GFLOP/s for each Mt (rows) × Nt (columns); ** marks the best tile; blank = not a candidate.

| Mt \ Nt | 32 | 64 | 128 |
|---|---|---|---|
| 8 | 50 | 53 | 53 |
| 16 | 80 | 42 | 82 |
| 32 | 97 | 98 | 102 |
| 64 | 113 | 105 | 114 |
| 128 | 122 | 122 | **124** |

PNG: `results/heatmap_2432x2432x2432.png`
