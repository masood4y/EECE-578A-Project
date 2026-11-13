//===- TileSizeModel.h - Analytical cache model for matmul tile sizes -----===//
//
// The v2b model from scripts/model.py, in plain C++ (no MLIR dependency):
//   1. candidates: power-of-two tiles that divide the shape, are multiples of
//      the register tile, and whose working set fits in L2
//   2. capacity:   line-rounded working set <= alpha * L2
//   3. conflicts:  the register kernel's A strip (RM x Kt) and B strip
//                  (Kt x RN) must each fit in L1 without any set receiving
//                  more than l1Slack * ways lines
//   4. objective:  lowest L2 traffic Q; ties go to the largest Kt
//
// Keep this file in step with scripts/model.py: scripts/check_model_port.sh
// compares the two.
//
//===----------------------------------------------------------------------===//

#ifndef TILESEL_TILESIZEMODEL_H
#define TILESEL_TILESIZEMODEL_H

#include <cstdint>
#include <optional>
#include <vector>

namespace tilesel {

/// Target machine. Defaults: AMD Ryzen AI 5 340, one Zen 5 core.
struct MachineModel {
  int64_t lineBytes = 64;
  int64_t elemBytes = 4;           // f32
  int64_t l1Bytes = 48 * 1024;
  int64_t l1Ways = 12;
  int64_t l2Bytes = 1024 * 1024;
  int64_t l2Ways = 16;
  int64_t regM = 8;                // register tile rows
  int64_t regN = 32;               // register tile columns
  double alpha = 0.75;             // usable fraction of L2
  double l1Slack = 1.0;            // allowed lines per L1 set, in ways

  int64_t elemsPerLine() const { return lineBytes / elemBytes; }
  int64_t l1Sets() const { return l1Bytes / (lineBytes * l1Ways); }
};

struct Tile {
  int64_t mt, nt, kt;
  bool operator==(const Tile &o) const {
    return mt == o.mt && nt == o.nt && kt == o.kt;
  }
};

/// Cache lines occupied by a row of x elements (row starts on a line).
int64_t linesFor(int64_t x, const MachineModel &m);

/// Candidate tiles for C[MxN] += A[MxK] * B[KxN], in search order.
std::vector<Tile> candidateTiles(int64_t M, int64_t K, int64_t N,
                                 const MachineModel &m);

/// Bytes one cache tile occupies, in whole lines.
int64_t workingSetBytes(const Tile &t, const MachineModel &m);

/// Lines moved into the cache for the whole matmul (C tile resident across
/// the k loop; A and B tiles reloaded).
double traffic(int64_t M, int64_t K, int64_t N, const Tile &t,
               const MachineModel &m);

/// Largest number of lines any L1 set receives from a block of `rows` rows,
/// each `rowBytes` long and `strideBytes` apart.
int64_t maxLinesPerSet(int64_t strideBytes, int64_t rows, int64_t rowBytes,
                       int64_t sets, const MachineModel &m);

/// True if the register kernel's A and B strips each fit in L1.
bool l1ConflictOk(int64_t M, int64_t K, int64_t N, const Tile &t,
                  const MachineModel &m);

/// The model's tile for this shape, or nothing if no candidate passes.
std::optional<Tile> selectTile(int64_t M, int64_t K, int64_t N,
                               const MachineModel &m);

} // namespace tilesel

#endif // TILESEL_TILESIZEMODEL_H
