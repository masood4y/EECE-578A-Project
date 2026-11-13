//===- TileSizeModel.cpp - Analytical cache model for matmul tile sizes ---===//

#include "TileSizeModel.h"

#include <cstdio>
#include <cstdlib>

namespace tilesel {

static const int64_t kMtChoices[] = {8, 16, 32, 64, 128, 256};
static const int64_t kNtChoices[] = {32, 64, 128, 256, 512};
static const int64_t kKtChoices[] = {8, 16, 32, 64, 128, 256, 512};

int64_t linesFor(int64_t x, const MachineModel &m) {
  int64_t l = m.elemsPerLine();
  return (x + l - 1) / l;
}

std::vector<Tile> candidateTiles(int64_t M, int64_t K, int64_t N,
                                 const MachineModel &m) {
  std::vector<Tile> out;
  for (int64_t mt : kMtChoices)
    for (int64_t nt : kNtChoices)
      for (int64_t kt : kKtChoices) {
        if (mt > M || nt > N || kt > K)
          continue;
        if (M % mt || N % nt || K % kt)
          continue;
        if (mt % m.regM || nt % m.regN)
          continue;
        // Unrounded working set must fit in L2 (as in candidates.py).
        if (m.elemBytes * (mt * kt + kt * nt + mt * nt) > m.l2Bytes)
          continue;
        out.push_back({mt, nt, kt});
      }
  return out;
}

int64_t workingSetBytes(const Tile &t, const MachineModel &m) {
  return m.lineBytes * (t.mt * linesFor(t.kt, m) + t.kt * linesFor(t.nt, m) +
                        t.mt * linesFor(t.nt, m));
}

double traffic(int64_t M, int64_t K, int64_t N, const Tile &t,
               const MachineModel &m) {
  // Same operation order as model.py, so results match bit for bit.
  double a = (double)M / (double)t.mt;
  double b = (double)N / (double)t.nt;
  double c = (double)K / (double)t.kt;
  int64_t ab = t.mt * linesFor(t.kt, m) + t.kt * linesFor(t.nt, m);
  int64_t cw = 2 * t.mt * linesFor(t.nt, m);
  return a * b * (c * (double)ab + (double)cw);
}

int64_t maxLinesPerSet(int64_t strideBytes, int64_t rows, int64_t rowBytes,
                       int64_t sets, const MachineModel &m) {
  std::vector<int64_t> count(sets, 0);
  int64_t nl = (rowBytes + m.lineBytes - 1) / m.lineBytes;
  int64_t best = 0;
  for (int64_t r = 0; r < rows; ++r) {
    int64_t first = (r * strideBytes) / m.lineBytes;
    for (int64_t l = 0; l < nl; ++l) {
      int64_t c = ++count[(first + l) % sets];
      if (c > best)
        best = c;
    }
  }
  return best;
}

bool l1ConflictOk(int64_t M, int64_t K, int64_t N, const Tile &t,
                  const MachineModel &m) {
  (void)M;
  int64_t kt = t.kt ? t.kt : K;   // no cache tile: k loop covers all of K
  int64_t sets = m.l1Sets();
  int64_t a = maxLinesPerSet(K * m.elemBytes, m.regM, kt * m.elemBytes, sets, m);
  int64_t b = maxLinesPerSet(N * m.elemBytes, kt, m.regN * m.elemBytes, sets, m);
  double limit = m.l1Slack * (double)m.l1Ways;
  return (double)a <= limit && (double)b <= limit;
}

/// Round to 9 significant digits, as model.py does with "%.9g", so that
/// traffic values equal up to rounding noise count as ties.
static double round9(double q) {
  char buf[64];
  std::snprintf(buf, sizeof buf, "%.9g", q);
  return std::strtod(buf, nullptr);
}

std::optional<Tile> selectTile(int64_t M, int64_t K, int64_t N,
                               const MachineModel &m) {
  std::optional<Tile> best;
  double bestQ = 0.0;
  int64_t bestKt = 0;
  for (const Tile &t : candidateTiles(M, K, N, m)) {
    if ((double)workingSetBytes(t, m) > m.alpha * (double)m.l2Bytes)
      continue;
    if (!l1ConflictOk(M, K, N, t, m))
      continue;
    double q = round9(traffic(M, K, N, t, m));
    // Key (q, -kt), smaller is better; the first tile wins exact ties.
    if (!best || q < bestQ || (q == bestQ && t.kt > bestKt)) {
      best = t;
      bestQ = q;
      bestKt = t.kt;
    }
  }
  return best;
}

} // namespace tilesel
