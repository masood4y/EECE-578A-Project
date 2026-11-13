// With apply=true the pass tiles each matmul with its pick: three scf.for
// loops (i, j, k) stepping by (Mt, Nt, Kt) around a smaller linalg.matmul.
// RUN: tile-opt --select-tile-sizes=apply=true %s | FileCheck %s

// 2176^3 -> 128 x 128 x 64
// CHECK-LABEL: func.func @mm_2176
// CHECK-NOT:   tile_sizes_selected
// CHECK:       scf.for {{.*}} step %c128
// CHECK:       scf.for {{.*}} step %c128
// CHECK:       scf.for {{.*}} step %c64
// CHECK:       linalg.matmul ins({{.*}} : memref<128x64xf32, strided<[2176, 1], offset: ?>>, memref<64x128xf32, strided<[2176, 1], offset: ?>>)
// CHECK-SAME:  outs({{.*}} : memref<128x128xf32, strided<[2176, 1], offset: ?>>)
func.func @mm_2176(%A: memref<2176x2176xf32>, %B: memref<2176x2176xf32>, %C: memref<2176x2176xf32>) {
  linalg.matmul ins(%A, %B : memref<2176x2176xf32>, memref<2176x2176xf32>)
                outs(%C : memref<2176x2176xf32>)
  return
}

// 2048^3 -> 256 x 512 x 8 (power of two: the L1 conflict check forces Kt = 8)
// CHECK-LABEL: func.func @mm_2048
// CHECK:       scf.for {{.*}} step %c256
// CHECK:       scf.for {{.*}} step %c512
// CHECK:       scf.for {{.*}} step %c8
// CHECK:       linalg.matmul ins({{.*}} : memref<256x8xf32, strided<[2048, 1], offset: ?>>, memref<8x512xf32, strided<[2048, 1], offset: ?>>)
// CHECK-SAME:  outs({{.*}} : memref<256x512xf32, strided<[2048, 1], offset: ?>>)
func.func @mm_2048(%A: memref<2048x2048xf32>, %B: memref<2048x2048xf32>, %C: memref<2048x2048xf32>) {
  linalg.matmul ins(%A, %B : memref<2048x2048xf32>, memref<2048x2048xf32>)
                outs(%C : memref<2048x2048xf32>)
  return
}
