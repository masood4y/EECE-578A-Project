//===- SelectTileSizes.cpp - Pick cache-tile sizes for linalg.matmul -------===//
//
// --select-tile-sizes: for every linalg.matmul on static, row-major f32
// memrefs, run the analytical cache model (TileSizeModel) and record its
// choice on the op as
//
//   linalg.matmul {tile_sizes_selected = array<i64: Mt, Nt, Kt>} ...
//
// Ops the model cannot handle are left untouched with a warning. With
// --select-tile-sizes=remarks=true the pass also reports each pick as a
// remark. (A later step will apply the tiling instead of only recording it.)
//
//===----------------------------------------------------------------------===//

#include "SelectTileSizes.h"
#include "TileSizeModel.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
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
    registry.insert<linalg::LinalgDialect, memref::MemRefDialect>();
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
    getOperation().walk([&](linalg::MatmulOp op) {
      // Operands: A (MxK), B (KxN), then C (MxN).
      if (op->getNumOperands() != 3) {
        op.emitWarning("select-tile-sizes: unexpected operand count; skipped");
        return;
      }
      auto aT = dyn_cast<MemRefType>(op->getOperand(0).getType());
      auto bT = dyn_cast<MemRefType>(op->getOperand(1).getType());
      auto cT = dyn_cast<MemRefType>(op->getOperand(2).getType());
      if (!aT || !bT || !cT) {
        op.emitWarning("select-tile-sizes: operands are not memrefs; skipped");
        return;
      }
      for (MemRefType t : {aT, bT, cT}) {
        if (!t.hasStaticShape() || !t.getElementType().isF32() ||
            !t.getLayout().isIdentity()) {
          op.emitWarning("select-tile-sizes: needs static, row-major f32 "
                         "memrefs; skipped");
          return;
        }
      }
      int64_t M = aT.getDimSize(0), K = aT.getDimSize(1), N = bT.getDimSize(1);

      std::optional<tilesel::Tile> t = tilesel::selectTile(M, K, N, m);
      if (!t) {
        op.emitWarning() << "select-tile-sizes: no valid tile for " << M
                         << "x" << K << "x" << N << "; skipped";
        return;
      }
      op->setAttr("tile_sizes_selected",
                  DenseI64ArrayAttr::get(ctx, {t->mt, t->nt, t->kt}));
      if (remarks)
        op.emitRemark() << "select-tile-sizes: " << M << "x" << K << "x" << N
                        << " -> tile " << t->mt << "x" << t->nt << "x"
                        << t->kt;
    });
  }
};

} // namespace

void tilesel::registerSelectTileSizesPass() {
  PassRegistration<SelectTileSizesPass>();
}
