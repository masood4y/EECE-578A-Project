//===- SelectTileSizes.h - Register the --select-tile-sizes pass ----------===//

#ifndef TILESEL_SELECTTILESIZES_H
#define TILESEL_SELECTTILESIZES_H

namespace tilesel {
/// Registers --select-tile-sizes with the global pass registry.
void registerSelectTileSizesPass();
} // namespace tilesel

#endif // TILESEL_SELECTTILESIZES_H
