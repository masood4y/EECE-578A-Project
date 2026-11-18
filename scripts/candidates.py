#!/usr/bin/env python3
"""candidates.py - list the cache-tile sizes to try for a matmul shape.

Usage:
  scripts/candidates.py M K N          print one "Mt Nt Kt" per line
  scripts/candidates.py --summary      count candidates and estimate sweep
                                       time for every shape in shapes.txt

Shape sets: with the environment variable SET=name (e.g. SET=heldout), the
scripts use scripts/shapes_name.txt and results/sweep_name.csv instead of
shapes.txt and sweep.csv, and add _name to the files they write.

Rules for a candidate (Mt, Nt, Kt):
  - Mt in {8..256}, Nt in {32..512}, Kt in {8..512}, powers of two
  - Mt a multiple of the register tile's 8 rows, Nt of its 32 columns
  - each tile divides its dimension (no partial tiles yet)
  - working set 4*(Mt*Kt + Kt*Nt + Mt*Nt) bytes <= L2 (1 MiB)
"0 0 0" (no cache tile, register tile only) is always listed first.
"""
import os
import sys

RM, RN = 8, 32                      # register tile
L2_BYTES = 1024 * 1024
MT_CHOICES = [8, 16, 32, 64, 128, 256]
NT_CHOICES = [32, 64, 128, 256, 512]
KT_CHOICES = [8, 16, 32, 64, 128, 256, 512]


def candidates(M, K, N):
    out = [(0, 0, 0)]
    for mt in MT_CHOICES:
        for nt in NT_CHOICES:
            for kt in KT_CHOICES:
                if mt > M or nt > N or kt > K:
                    continue
                if M % mt or N % nt or K % kt:
                    continue
                if mt % RM or nt % RN:
                    continue
                if 4 * (mt * kt + kt * nt + mt * nt) > L2_BYTES:
                    continue
                out.append((mt, nt, kt))
    return out


def dataset(name=None):
    """(shapes file, sweep csv, output suffix) for a shape set. name defaults
    to the SET environment variable; empty means the original 12 shapes."""
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.dirname(here)
    name = os.environ.get("SET", "") if name is None else name
    suffix = f"_{name}" if name else ""
    return (os.path.join(here, f"shapes{suffix}.txt"),
            os.path.join(root, "results", f"sweep{suffix}.csv"),
            suffix)


def use_set_flag(argv):
    """Handle --set NAME on the command line (same as SET=NAME); returns argv
    without it."""
    if "--set" in argv:
        i = argv.index("--set")
        os.environ["SET"] = argv[i + 1]
        argv = argv[:i] + argv[i + 2:]
    return argv


def read_shapes(path):
    shapes = []
    with open(path) as f:
        for line in f:
            line = line.split("#", 1)[0].split()
            if len(line) >= 3:
                shapes.append((int(line[0]), int(line[1]), int(line[2]),
                               line[3] if len(line) > 3 else ""))
    return shapes


def reps_for(M, K, N):
    """Timed runs and warm-ups, matching sweep.sh."""
    return (5, 2) if 2.0 * M * K * N >= 2 ** 34 else (20, 5)


def summary(path):
    # Rough estimate: ~3 s to build each kernel, kernel at ~60 GFLOP/s,
    # plus one correctness run.
    total_runs, total_s = 0, 0.0
    print(f"{'shape':>18} {'group':>11} {'cands':>6} {'est. time':>10}")
    for M, K, N, group in read_shapes(path):
        c = candidates(M, K, N)
        reps, warm = reps_for(M, K, N)
        per = 3.0 + (reps + warm + 1) * 2.0 * M * K * N / 60e9
        t = len(c) * per
        total_runs += len(c)
        total_s += t
        print(f"{M:>5}x{K:>5}x{N:>5} {group:>11} {len(c):>6} {t / 60:>8.0f} min")
    print(f"{'total':>18} {'':>11} {total_runs:>6} {total_s / 3600:>7.1f} h")


def main(argv):
    argv = use_set_flag(argv)
    if len(argv) == 2 and argv[1] == "--summary":
        summary(dataset()[0])
    elif len(argv) == 4:
        M, K, N = (int(x) for x in argv[1:])
        for mt, nt, kt in candidates(M, K, N):
            print(mt, nt, kt)
    else:
        sys.stderr.write(__doc__)
        return 2
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv))
    except BrokenPipeError:          # e.g. piped into head
        os._exit(0)
