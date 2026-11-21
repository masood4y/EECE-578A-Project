#!/usr/bin/env python3
"""coleman_mckinley.py - the Coleman-McKinley Tile Size Selection (TSS)
algorithm (PLDI 1995), adapted as a baseline for this project.

The algorithm (paper, Figures 4-5) picks a 2-D tile of the one array that is
reused across the innermost tiled loop, for a direct-mapped cache of CS
elements with lines of CLS elements, in an array whose columns (contiguous
runs) are N elements apart:

  1. Candidate column sizes come from Euclid's algorithm on (CS, N): each
     remainder is a column size whose columns tile the cache without
     overlapping (no self-interference).
  2. For each, the most rows (columns of the tile, in the paper's terms) that
     fit without self-interference ("computeRows", Figure 4).
  3. Keep the candidate with a larger working set than the current best that
     still fits (working set TJ*TK + TJ + CLS < CS) and has a lower
     cross-interference rate CIR = (2*TJ + TK) / (TJ*TK).
  4. If nothing fits, shrink the initial tile's column size by CLS until it
     does.

Adaptation to this project (see NOTES.md):
  - The reused array is B: its Kt x Nt block is reused across the Mt rows of
    a cache tile. TSS's column size (contiguous run) -> Nt; its rows -> Kt;
    the leading dimension (row stride) -> N; the row bound -> K.
  - Mt: the paper does not tile the reuse loop. Mt = the largest swept value
    that divides M (the closest to "untiled" the sweep has measured).
  - Associativity: ignored, as in the paper; CS = the full cache size.
    Evaluated for L1 (CM-L1) and for L2 (CM-L2).
  - TSS's tile is rounded down to the nearest swept tile (a sub-tile of an
    interference-free tile is still interference-free), or up to the
    smallest swept value if it is below it.

Usage:
  scripts/coleman_mckinley.py --selftest    check computeRows against brute
                                            force and the paper's example
  scripts/coleman_mckinley.py M K N         show TSS's raw and snapped tiles
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import candidates as cand  # noqa: E402

F32 = 4
LINE_ELEMS = 16                       # 64-byte lines of f32
L1_ELEMS = 48 * 1024 // F32
L2_ELEMS = 1024 * 1024 // F32


# ---- Figure 4: rows without self-interference --------------------------------

def compute_rows(col, CS, N):
    """Most consecutive columns of length `col`, starting N apart, that fit
    in a direct-mapped cache of CS elements without overlapping (paper's
    Figure 4, analytic form)."""
    cols_per_set = CS // N
    r1 = CS % N
    if col == N or r1 == 0:
        return cols_per_set
    set_diff = N - r1
    if col == r1 and col > set_diff:
        return cols_per_set + 1
    cols_per_n = N // set_diff
    gap = N % set_diff
    cols_per_setdiff = set_diff // col
    cols_per_gap = gap // col
    return (cols_per_setdiff * cols_per_n * cols_per_set
            + cols_per_gap * cols_per_set
            + cols_per_setdiff * (r1 // set_diff)
            + cols_per_gap)


def rows_brute(col, CS, N, limit=None):
    """Same quantity by simulation: place column c at offset (c*N) mod CS and
    stop at the first overlap with an earlier column. Accepted intervals
    never overlap, so a sorted list of starts finds conflicts by bisection."""
    import bisect
    starts, ends = [], []             # disjoint intervals, sorted by start

    def clashes(a, b):
        i = bisect.bisect_left(starts, b)          # intervals starting before b
        return i > 0 and ends[i - 1] > a

    c = 0
    while limit is None or c < limit:
        if (c + 1) * col > CS:
            return c
        s = (c * N) % CS
        segs = [(s, s + col)] if s + col <= CS else [(s, CS), (0, s + col - CS)]
        if any(clashes(x, y) for x, y in segs):
            return c
        for x, y in segs:
            i = bisect.bisect_left(starts, x)
            starts.insert(i, x)
            ends.insert(i, y)
        c += 1
    return c


def rows(col, CS, N):
    """computeRows, trusted only where it agrees with brute force (the
    paper's figure was partly unreadable; see --selftest)."""
    a = compute_rows(col, CS, N)
    b = rows_brute(col, CS, N, limit=a + 1)
    return min(a, b)


# ---- Figure 5: TSS ----------------------------------------------------------

def wset(tj, tk, cls):
    return tj * tk + tj + cls


def cir(tj, tk):
    return (2 * tj + tk) / (tj * tk)


def tss(CS, CLS, N, M):
    """Coleman-McKinley TSS. Returns (column size, rows) = (TJ, TK)."""
    best_col = old_col = N
    best_row = row_size = CS // N
    col_size = CS - best_col * best_row
    while col_size > CLS and old_col % col_size != 0 and row_size < M:
        row_size = rows(col_size, CS, N)
        tmp = (col_size // CLS) * CLS if col_size != N else col_size
        if tmp > 0 and row_size > 0:
            w_new, w_best = wset(tmp, row_size, CLS), wset(best_col, best_row, CLS)
            if w_new > w_best and w_new < CS and cir(tmp, row_size) < cir(best_col, best_row):
                best_col, best_row = tmp, row_size
            elif wset(best_col, best_row, CLS) >= CS and w_new < CS:
                # Paper: the initial tile may not fit at all; a fitting
                # candidate then replaces it.
                best_col, best_row = tmp, row_size
        tmp = col_size
        col_size = old_col % col_size
        old_col = tmp
    # Step 6: shrink the column size until the working set fits.
    while wset(best_col, best_row, CLS) >= CS and best_col > CLS:
        best_col -= CLS
    best_row = min(best_row, M)
    return best_col, best_row


# ---- Adaptation to this project ---------------------------------------------

def snap_down(x, choices):
    ok = [c for c in choices if c <= x]
    return max(ok) if ok else min(choices)


def pick(shape, cache_elems):
    """Coleman-McKinley baseline tile (Mt, Nt, Kt) for C[MxN] += A[MxK]*B[KxN].
    Returns (tile, raw TSS (TJ, TK))."""
    M, K, N = shape
    tj, tk = tss(cache_elems, LINE_ELEMS, N, K)
    cands = cand.candidates(M, K, N)
    tiles = [t for t in cands if t[0] > 0]
    if not tiles:
        return None, (tj, tk)
    mt = max(t[0] for t in tiles)                  # largest swept Mt (paper: untiled)
    nts = sorted({t[1] for t in tiles if t[0] == mt})
    nt = snap_down(tj, nts)
    kts = sorted({t[2] for t in tiles if t[0] == mt and t[1] == nt})
    kt = snap_down(tk, kts) if kts else None
    if kt is None:
        return None, (tj, tk)
    return (mt, nt, kt), (tj, tk)


# ---- Self-test --------------------------------------------------------------

def selftest():
    ok = True
    # Paper's worked example: CS = 1024, N = 200, column size 24 -> 41 rows.
    r = compute_rows(24, 1024, 200)
    print(f"paper example: computeRows(24, CS=1024, N=200) = {r} (paper: 41)")
    ok &= r == 41
    rb = rows_brute(24, 1024, 200)
    print(f"brute force on the same case: {rb}")
    ok &= rb >= 41
    # Formula vs brute force, on the inputs TSS actually uses: column sizes
    # from the Euclid sequence of (CS, N), larger than one cache line.
    import random
    random.seed(1995)
    worse = better = same = 0
    tested = 0
    while tested < 3000:
        CS = random.choice([1024, 2048, 4096, 8192, 12288, 16384, 65536])
        N = random.randint(17, 5000)
        if CS % N == 0:
            continue
        a, b = CS, N
        while b:
            a, b = b, a % b
            if b <= LINE_ELEMS:
                continue
            tested += 1
            f = compute_rows(b, CS, N)
            r = rows_brute(b, CS, N, limit=f + 1)
            if f > r:
                worse += 1    # formula claims more rows than really fit
            elif f < r:
                better += 1   # formula is conservative
            else:
                same += 1
    print(f"computeRows vs brute force on {tested} Euclid-sequence column sizes "
          f"(the inputs TSS uses): equal {same}, formula too many rows {worse}, "
          f"formula too few {better}")
    print("rows() uses min(formula, brute force), so it never claims an "
          "overlapping tile.")
    return 0 if ok else 1


def main(argv):
    if len(argv) == 2 and argv[1] == "--selftest":
        return selftest()
    if len(argv) == 4:
        s = tuple(int(x) for x in argv[1:])
        for name, cs in [("CM-L1", L1_ELEMS), ("CM-L2", L2_ELEMS)]:
            t, raw = pick(s, cs)
            print(f"{name}: TSS tile Nt x Kt = {raw[0]} x {raw[1]} -> swept tile {t}")
        return 0
    sys.stderr.write(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
