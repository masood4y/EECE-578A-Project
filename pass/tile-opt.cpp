//===- tile-opt.cpp - mlir-opt plus the --select-tile-sizes pass ----------===//
//
// Like mlir-opt, but with only the dialects this project uses, all of MLIR's
// own passes, and --select-tile-sizes.
//
//===----------------------------------------------------------------------===//

#include "SelectTileSizes.h"

#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/Transforms/TilingInterfaceImpl.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/Tools/mlir-opt/MlirOptMain.h"

int main(int argc, char **argv) {
  mlir::DialectRegistry registry;
  registry.insert<mlir::affine::AffineDialect, mlir::arith::ArithDialect,
                  mlir::func::FuncDialect, mlir::linalg::LinalgDialect,
                  mlir::memref::MemRefDialect, mlir::scf::SCFDialect,
                  mlir::tensor::TensorDialect>();
  // linalg ops only implement TilingInterface once these are registered;
  // --select-tile-sizes=apply=true needs them.
  mlir::linalg::registerTilingInterfaceExternalModels(registry);
  tilesel::registerSelectTileSizesPass();
  return mlir::asMainReturnCode(mlir::MlirOptMain(
      argc, argv, "tile-opt: MLIR optimizer with --select-tile-sizes\n",
      registry));
}
