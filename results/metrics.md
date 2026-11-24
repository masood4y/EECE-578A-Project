# Week 5 metrics

Selection time: median over trials of (pass time ÷ 200), one thread, from `--mlir-timing`. tile-opt call: wall time of the whole process on one matmul.
Sweep cost: estimated as candidates × build overhead (0.26 s, measured) + Σ (warm-up + timed runs) × median run time. Excludes the harness's correctness check, so it is a lower bound.

| Shape | Model: selection | tile-opt call | Sweep: candidates | Sweep: est. time | Ratio |
|---|---:|---:|---:|---:|---:|
| 512³ | 136 µs | 11.2 ms | 203 | 63 s | 5×10⁵ |
| 128×3072×768 | 109 µs | 11.3 ms | 141 | 55 s | 5×10⁵ |
| 128×768×3072 | 68 µs | 10.8 ms | 151 | 82 s | 1×10⁶ |
| 1088³ | 14 µs | 11.0 ms | 33 | 25 s | 2×10⁶ |
| 1536³ | 137 µs | 11.3 ms | 203 | 7 min | 3×10⁶ |
| 2048³ | 131 µs | 10.8 ms | 203 | 8 min | 4×10⁶ |
| 2176³ | 33 µs | 11.0 ms | 76 | 3 min | 5×10⁶ |
| 2304³ | 76 µs | 10.8 ms | 145 | 6 min | 4×10⁶ |
| 2432³ | 33 µs | 11.0 ms | 76 | 4 min | 7×10⁶ |
| 2560³ | 136 µs | 10.9 ms | 203 | 11 min | 5×10⁶ |
| 1024×4096×4096 | 132 µs | 11.5 ms | 203 | 19 min | 9×10⁶ |
| 4096×1024×4096 | 132 µs | 10.8 ms | 203 | 18 min | 8×10⁶ |
| 2816³ | 76 µs | 10.7 ms | 145 | 11 min | 8×10⁶ |
| 5120×1024×5120 | 132 µs | 10.6 ms | 203 | 28 min | 1×10⁷ |
| 3072³ | 132 µs | 11.7 ms | 203 | 31 min | 1×10⁷ |
| 3328³ | 76 µs | 10.8 ms | 145 | 17 min | 1×10⁷ |
| 4096³ | 132 µs | 10.4 ms | 203 | 74 min | 3×10⁷ |
| **all 17** | **1.7 ms** | | | **4.0 h** | |

Code size: `.text` bytes of the kernel object `mm.o` (register tile in both).

| Shape | No cache tile | Model's tile | Change |
|---|---:|---:|---:|
| 128×768×3072 | 823 | 935 | +112 (+14%) |
| 2048³ | 823 | 983 | +160 (+19%) |
| 2304³ | 839 | 983 | +144 (+17%) |
