# Model evaluation

Capacity fraction α = 0.75 of L2; L1 slack = 1.0 (up to 12 lines per L1 set). Each variant picks a tile per shape from the model alone; regret = its measured runtime ÷ the fastest measured runtime − 1.

## Picks and regret

| Shape | Group | Best measured | L1-fit | L2-fit | CM-L1 | CM-L2 | v1 cap+traffic | v2 +L1 conflicts | v2b +large Kt | v3 +L2 conflicts |
|---|---|---|---|---|---|---|---|---|---|---|
| 2432×2432×2432 | noconflict | 128×128×128 | 16% 64×64×64 | 0% 128×128×128 | 15% 128×128×8 | 0% 128×128×128 | 11% 128×128×16 | 11% 128×128×16 | 2% 128×128×64 | 11% 128×128×16 |
| 2816×2816×2816 | noconflict | 256×256×256 | 25% 64×64×64 | 0% 256×256×256 | 10% 256×256×8 | 0% 256×256×64 | 7% 256×256×16 | 7% 256×256×16 | 2% 256×256×32 | 7% 256×256×16 |
| 3328×3328×3328 | noconflict | 256×256×256 | 28% 64×64×64 | 0% 256×256×256 | 11% 256×256×8 | 0% 256×256×256 | 8% 256×256×16 | 8% 256×256×16 | 2% 256×256×32 | 8% 256×256×16 |
| 1536×1536×1536 | partial | 256×512×32 | 11% 64×64×64 | 3% 256×256×256 | 3% 256×512×8 | 1% 256×512×128 | 1% 256×512×16 | 1% 256×512×16 | 1% 256×512×16 | 1% 256×512×16 |
| 5120×1024×5120 | conflict | 256×512×8 | 46% 64×64×64 | 34% 256×256×256 | 0% 256×512×8 | 24% 256×512×32 | 13% 256×512×16 | 0% 256×512×8 | 0% 256×512×8 | 0% 256×512×8 |
| **geometric mean** | | | **25%** | **7%** | **8%** | **5%** | **8%** | **5%** | **1%** | **5%** |

## L1 conflict check

Kt values the check allows (any Mt, Nt), and the Kt of the fastest measured tile.

| Shape | Group | Allowed Kt | Best measured Kt |
|---|---|---|---|
| 2432×2432×2432 | noconflict | 8, 16, 32, 64 | 128 |
| 2816×2816×2816 | noconflict | 8, 16, 32 | 256 |
| 3328×3328×3328 | noconflict | 8, 16, 32 | 256 |
| 1536×1536×1536 | partial | 8, 16 | 32 |
| 5120×1024×5120 | conflict | 8 | 8 |

## Model accuracy

Spearman rank correlation between predicted traffic Q and measured runtime, over all tiled candidates of each shape (1 = perfect ordering, 0 = no relation). Second column: the same, using only candidates that pass the capacity and L1 conflict checks.

| Shape | Group | ρ (all) | ρ (passing v2 checks) | candidates passing |
|---|---|---|---|---|
| 2432×2432×2432 | noconflict | 0.84 | 0.82 | 60 of 75 |
| 2816×2816×2816 | noconflict | 0.91 | 0.92 | 72 of 144 |
| 3328×3328×3328 | noconflict | 0.91 | 0.91 | 72 of 144 |
| 1536×1536×1536 | partial | 0.63 | 0.45 | 60 of 202 |
| 5120×1024×5120 | conflict | 0.81 | 0.75 | 30 of 202 |
