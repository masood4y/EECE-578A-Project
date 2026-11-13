# Sweep analysis

Source: `results/sweep.csv` (1967 passing runs, 0 failing).

## Coverage

| Shape | Group | Candidates | Passed | Missing |
|---|---|---|---|---|
| 512×512×512 | control | 203 | 203 | 0 |
| 1088×1088×1088 | control | 33 | 33 | 0 |
| 128×768×3072 | conflict | 151 | 151 | 0 |
| 128×3072×768 | control | 141 | 141 | 0 |
| 2048×2048×2048 | pow2 | 203 | 203 | 0 |
| 4096×4096×4096 | pow2 | 203 | 203 | 0 |
| 3072×3072×3072 | conflict | 203 | 203 | 0 |
| 2176×2176×2176 | noconflict | 76 | 76 | 0 |
| 2304×2304×2304 | noconflict | 145 | 145 | 0 |
| 2560×2560×2560 | noconflict | 203 | 203 | 0 |
| 4096×1024×4096 | nonsquare | 203 | 203 | 0 |
| 1024×4096×4096 | nonsquare | 203 | 203 | 0 |

## Best tile per shape

Working set = 4 × (Mt·Kt + Kt·Nt + Mt·Nt) bytes for the best tile; *fits in* = the smallest cache level it fits (L1d 48 KiB, L2 1 MiB, L3 16 MiB). Candidates were limited to working sets ≤ 1 MiB.

| Shape | Group | Best tile | Best GFLOP/s | No cache tile | Best ÷ no tile | Best ÷ worst | Working set | Fits in | % of L2 |
|---|---|---|---|---|---|---|---|---|---|
| 512×512×512 | control | 128×256×512 | 133.1 | 130.1 | 1.02× | 1.67× | 896 KiB | L2 | 88% |
| 1088×1088×1088 | control | 16×32×64 | 136.0 | 131.1 | 1.04× | 1.29× | 14 KiB | L1 | 1% |
| 128×768×3072 | conflict | 128×512×8 | 74.7 | 51.9 | 1.44× | 2.91× | 276 KiB | L2 | 27% |
| 128×3072×768 | control | 128×256×64 | 129.3 | 124.5 | 1.04× | 2.15× | 224 KiB | L2 | 22% |
| 2048×2048×2048 | pow2 | 256×512×8 | 69.3 | 45.5 | 1.52× | 2.42× | 536 KiB | L2 | 52% |
| 4096×4096×4096 | pow2 | 64×512×8 | 55.5 | 35.4 | 1.57× | 2.46× | 146 KiB | L2 | 14% |
| 3072×3072×3072 | conflict | 256×512×8 | 70.0 | 35.0 | 2.00× | 2.90× | 536 KiB | L2 | 52% |
| 2176×2176×2176 | noconflict | 128×128×128 | 123.3 | 60.5 | 2.04× | 2.63× | 192 KiB | L2 | 19% |
| 2304×2304×2304 | noconflict | 256×256×64 | 124.3 | 44.9 | 2.77× | 3.15× | 384 KiB | L2 | 38% |
| 2560×2560×2560 | noconflict | 256×512×32 | 113.1 | 46.2 | 2.45× | 3.12× | 608 KiB | L2 | 59% |
| 4096×1024×4096 | nonsquare | 256×512×8 | 57.0 | 43.1 | 1.32× | 2.22× | 536 KiB | L2 | 52% |
| 1024×4096×4096 | nonsquare | 256×512×8 | 55.4 | 35.8 | 1.55× | 2.20× | 536 KiB | L2 | 52% |

Smallest cache the best tile fits in: 1 in L1, 11 in L2 (of 12 shapes).

## Baseline regret

Regret = runtime ÷ best runtime − 1. 0% means the baseline picked the best tile.

| Shape | no cache tile | fixed 32^3 | fixed 64^3 | L1-fit (square) | L2-fit (square) |
|---|---|---|---|---|---|
| 512×512×512 | 2% | 14% | 9% | 9% (64×64×64) | 2% (256×256×256) |
| 1088×1088×1088 | 4% | 7% | 5% | 5% (64×64×64) | 5% (64×64×64) |
| 128×768×3072 | 44% | 80% | 50% | 50% (64×64×64) | 38% (128×128×128) |
| 128×3072×768 | 4% | 13% | 6% | 6% (64×64×64) | 0% (128×128×128) |
| 2048×2048×2048 | 52% | 36% | 18% | 18% (64×64×64) | 9% (256×256×256) |
| 4096×4096×4096 | 57% | 27% | 10% | 10% (64×64×64) | 6% (256×256×256) |
| 3072×3072×3072 | 100% | 58% | 44% | 44% (64×64×64) | 31% (256×256×256) |
| 2176×2176×2176 | 104% | 23% | 13% | 13% (64×64×64) | 0% (128×128×128) |
| 2304×2304×2304 | 177% | 35% | 21% | 21% (64×64×64) | 0% (256×256×256) |
| 2560×2560×2560 | 145% | 37% | 27% | 27% (64×64×64) | 3% (256×256×256) |
| 4096×1024×4096 | 32% | 38% | 11% | 11% (64×64×64) | 7% (256×256×256) |
| 1024×4096×4096 | 55% | 28% | 9% | 9% (64×64×64) | 2% (256×256×256) |
| **geometric mean** | **56%** | **32%** | **18%** | **18%** | **8%** |

Fixed tiles that do not divide a shape (or break the register-tile rules) are shown as –. L1-fit and L2-fit are the largest square candidate tiles whose working set fits in 48 KiB and 1 MiB.

### Heatmap: 2176×2176×2176, Kt = 128

GFLOP/s for each Mt (rows) × Nt (columns); ** marks the best tile; blank = not a candidate.

| Mt \ Nt | 32 | 64 | 128 |
|---|---|---|---|
| 8 | 59 | 62 | 58 |
| 16 | 85 | 49 | 87 |
| 32 | 102 | 101 | 104 |
| 64 | 113 | 114 | 116 |
| 128 | 121 | 122 | **123** |

PNG: `results/heatmap_2176x2176x2176.png`
