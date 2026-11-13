//===- SelectTileSizes.cpp - Pick cache-tile sizes for linalg.matmul -------===//
//
// --select-tile-sizes: for every linalg.matmul on static, row-major f32
// memrefs, run the analytical cache model (TileSizeModel) and record its
// choice on the op as
//
//   linalg.matmul {tile_sizes_selected = array<i64: Mt, Nt, Kt>} ...
//
// With --select-tile-sizes=apply=true the pass instead cache-tiles the op
// with those sizes (scf.for loops around a smaller linalg.matmul, the same
// structure transform.structured.tile_using_for produces). Ops the model
// cannot handle are left untouched with a warning. With remarks=true the pass
// also reports each pick as a remark.
//
//===----------------------------------------------------------------------===//

#include "SelectTileSizes.h"
#include "TileSizeModel.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/SCF/Transforms/TileUsingInterface.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/TilingInterface.h"
#include "mlir/Pass/Pass.h"

using namespace mlir;

namespace {

struct SelectTileSizesPass
    : public PassWrapper<SelectTileSizesPass, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(SelectTileSizesPass)

  SelectTileSizesPass() = default;
  SelectTileSizesPass(const SelectTileSizesPass &other) : PassWrapper(other) {}

  StringRef getArgument() const final { return "select-tile-sizes"; }
  StringRef getDescription() const final {
    return "Choose cache-tile sizes for linalg.matmul with an analytical "
           "cache model";
  }

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<affine::AffineDialect, arith::ArithDialect,
                    linalg::LinalgDialect, memref::MemRefDialect,
                    scf::SCFDialect>();
  }

  // Machine description. Defaults: AMD Ryzen AI 5 340 (Zen 5 core).
  Option<int> lineBytes{*this, "line-bytes", llvm::cl::desc("Cache line size"),
                        llvm::cl::init(64)};
  Option<int> l1Bytes{*this, "l1-bytes", llvm::cl::desc("L1d size in bytes"),
                      llvm::cl::init(48 * 1024)};
  Option<int> l1Ways{*this, "l1-ways", llvm::cl::desc("L1d associativity"),
                     llvm::cl::init(12)};
  Option<int> l2Bytes{*this, "l2-bytes", llvm::cl::desc("L2 size in bytes"),
                      llvm::cl::init(1024 * 1024)};
  Option<int> l2Ways{*this, "l2-ways", llvm::cl::desc("L2 associativity"),
                     llvm::cl::init(16)};
  Option<int> regM{*this, "reg-m", llvm::cl::desc("Register-tile rows"),
                   llvm::cl::init(8)};
  Option<int> regN{*this, "reg-n", llvm::cl::desc("Register-tile columns"),
                   llvm::cl::init(32)};
  Option<double> alpha{*this, "alpha",
                       llvm::cl::desc("Usable fraction of L2"),
                       llvm::cl::init(0.75)};
  Option<double> l1Slack{*this, "l1-slack",
                         llvm::cl::desc("Allowed lines per L1 set, in ways"),
                         llvm::cl::init(1.0)};
  Option<bool> remarks{*this, "remarks",
                       llvm::cl::desc("Report each pick as a remark"),
                       llvm::cl::init(false)};
  Option<bool> apply{*this, "apply",
                     llvm::cl::desc("Cache-tile each matmul with its pick "
                                    "instead of only recording it"),
                     llvm::cl::init(false)};

  void runOnOperation() override {
    tilesel::MachineModel m;
    m.lineBytes = lineBytes;
    m.elemBytes = 4;
    m.l1Bytes = l1Bytes;
    m.l1Ways = l1Ways;
    m.l2Bytes = l2Bytes;
    m.l2Ways = l2Ways;
    m.regM = regM;
    m.regN = regN;
    m.alpha = alpha;
    m.l1Slack = l1Slack;

    MLIRContext *ctx = &getContext();
    // Collect first: tiling replaces ops, which must not happen mid-walk.
    SmallVector<linalg::MatmulOp> matmuls;
    getOperation().walk([&](linalg::MatmulOp op) { matmuls.push_back(op); });
    IRRewriter rewriter(ctx);

    for (linalg::MatmulOp op : matmuls) {
      // Operands: A (MxK), B (KxN), then C (MxN).
      if (op->getNumOperands() != 3) {
        op.emitWarning("select-tile-sizes: unexpected operand count; skipped");
        continue;
      }
      auto aT = dyn_cast<MemRefType>(op->getOperand(0).getType());
      auto bT = dyn_cast<MemRefType>(op->getOperand(1).getType());
      auto cT = dyn_cast<MemRefType>(op->getOperand(2).getType());
      if (!aT || !bT || !cT) {
        op.emitWarning("select-tile-sizes: operands are not memrefs; skipped");
        continue;
      }
      auto supported = [](MemRefType t) {
        return t.hasStaticShape() && t.getElementType().isF32() &&
               t.getLayout().isIdentity();
      };
      if (!supported(aT) || !supported(bT) || !supported(cT)) {
        op.emitWarning("select-tile-sizes: needs static, row-major f32 "
                       "memrefs; skipped");
        continue;
      }
      int64_t M = aT.getDimSize(0), K = aT.getDimSize(1), N = bT.getDimSize(1);

      std::optional<tilesel::Tile> t = tilesel::selectTile(M, K, N, m);
      if (!t) {
        op.emitWarning() << "select-tile-sizes: no valid tile for " << M
                         << "x" << K << "x" << N << "; skipped";
        continue;
      }
      if (remarks)
        op.emitRemark() << "select-tile-sizes: " << M << "x" << K << "x" << N
                        << " -> tile " << t->mt << "x" << t->nt << "x"
                        << t->kt;
      if (!apply) {
        op->setAttr("tile_sizes_selected",
                    DenseI64ArrayAttr::get(ctx, {t->mt, t->nt, t->kt}));
        continue;
      }

      // Tile the (i, j, k) loops by (Mt, Nt, Kt) into scf.for loops.
      auto tilingOp = dyn_cast<TilingInterface>(op.getOperation());
      if (!tilingOp) {
        op.emitError("select-tile-sizes: linalg.matmul has no TilingInterface "
                     "(tiling interface models not registered?)");
        return signalPassFailure();
      }
      scf::SCFTilingOptions options;
      options.setTileSizes(
          getAsIndexOpFoldResult(ctx, ArrayRef<int64_t>{t->mt, t->nt, t->kt}));
      options.setLoopType(scf::SCFTilingOptions::LoopType::ForOp);
      rewriter.setInsertionPoint(op);
      FailureOr<scf::SCFTilingResult> tiled =
          scf::tileUsingSCF(rewriter, tilingOp, options);
      if (failed(tiled)) {
        op.emitError("select-tile-sizes: tiling failed");
        return signalPassFailure();
      }
      // On memrefs the matmul has no results, so this simply erases it.
      rewriter.replaceOp(op, tiled->replacements);
    }
  }
};

} // namespace

void tilesel::registerSelectTileSizesPass() {
  PassRegistration<SelectTileSizesPass>();
}
