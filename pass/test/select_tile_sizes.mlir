// Expected picks come from scripts/model.py --picks (the Python prototype).
// RUN: tile-opt --select-tile-sizes %s | FileCheck %s

// CHECK-LABEL: func.func @mm_512x512x512
// CHECK: linalg.matmul
// CHECK-SAME: tile_sizes_selected = array<i64: 256, 512, 16>
func.func @mm_512x512x512(%A: memref<512x512xf32>, %B: memref<512x512xf32>, %C: memref<512x512xf32>) {
  linalg.matmul ins(%A, %B : memref<512x512xf32>, memref<512x512xf32>)
                outs(%C : memref<512x512xf32>)
  return
}

// CHECK-LABEL: func.func @mm_1088x1088x1088
// CHECK: linalg.matmul
// CHECK-SAME: tile_sizes_selected = array<i64: 64, 64, 64>
func.func @mm_1088x1088x1088(%A: memref<1088x1088xf32>, %B: memref<1088x1088xf32>, %C: memref<1088x1088xf32>) {
  linalg.matmul ins(%A, %B : memref<1088x1088xf32>, memref<1088x1088xf32>)
                outs(%C : memref<1088x1088xf32>)
  return
}

// CHECK-LABEL: func.func @mm_128x768x3072
// CHECK: linalg.matmul
// CHECK-SAME: tile_sizes_selected = array<i64: 128, 512, 8>
func.func @mm_128x768x3072(%A: memref<128x768xf32>, %B: memref<768x3072xf32>, %C: memref<128x3072xf32>) {
  linalg.matmul ins(%A, %B : memref<128x768xf32>, memref<768x3072xf32>)
                outs(%C : memref<128x3072xf32>)
  return
}

// CHECK-LABEL: func.func @mm_128x3072x768
// CHECK: linalg.matmul
// CHECK-SAME: tile_sizes_selected = array<i64: 128, 256, 32>
func.func @mm_128x3072x768(%A: memref<128x3072xf32>, %B: memref<3072x768xf32>, %C: memref<128x768xf32>) {
  linalg.matmul ins(%A, %B : memref<128x3072xf32>, memref<3072x768xf32>)
                outs(%C : memref<128x768xf32>)
  return
}

// CHECK-LABEL: func.func @mm_2048x2048x2048
// CHECK: linalg.matmul
// CHECK-SAME: tile_sizes_selected = array<i64: 256, 512, 8>
func.func @mm_2048x2048x2048(%A: memref<2048x2048xf32>, %B: memref<2048x2048xf32>, %C: memref<2048x2048xf32>) {
  linalg.matmul ins(%A, %B : memref<2048x2048xf32>, memref<2048x2048xf32>)
                outs(%C : memref<2048x2048xf32>)
  return
}

// CHECK-LABEL: func.func @mm_4096x4096x4096
// CHECK: linalg.matmul
// CHECK-SAME: tile_sizes_selected = array<i64: 256, 512, 8>
func.func @mm_4096x4096x4096(%A: memref<4096x4096xf32>, %B: memref<4096x4096xf32>, %C: memref<4096x4096xf32>) {
  linalg.matmul ins(%A, %B : memref<4096x4096xf32>, memref<4096x4096xf32>)
                outs(%C : memref<4096x4096xf32>)
  return
}

// CHECK-LABEL: func.func @mm_3072x3072x3072
// CHECK: linalg.matmul
// CHECK-SAME: tile_sizes_selected = array<i64: 256, 512, 8>
func.func @mm_3072x3072x3072(%A: memref<3072x3072xf32>, %B: memref<3072x3072xf32>, %C: memref<3072x3072xf32>) {
  linalg.matmul ins(%A, %B : memref<3072x3072xf32>, memref<3072x3072xf32>)
                outs(%C : memref<3072x3072xf32>)
  return
}

// CHECK-LABEL: func.func @mm_2176x2176x2176
// CHECK: linalg.matmul
// CHECK-SAME: tile_sizes_selected = array<i64: 128, 128, 64>
func.func @mm_2176x2176x2176(%A: memref<2176x2176xf32>, %B: memref<2176x2176xf32>, %C: memref<2176x2176xf32>) {
  linalg.matmul ins(%A, %B : memref<2176x2176xf32>, memref<2176x2176xf32>)
                outs(%C : memref<2176x2176xf32>)
  return
}

// CHECK-LABEL: func.func @mm_2304x2304x2304
// CHECK: linalg.matmul
// CHECK-SAME: tile_sizes_selected = array<i64: 256, 256, 32>
func.func @mm_2304x2304x2304(%A: memref<2304x2304xf32>, %B: memref<2304x2304xf32>, %C: memref<2304x2304xf32>) {
  linalg.matmul ins(%A, %B : memref<2304x2304xf32>, memref<2304x2304xf32>)
                outs(%C : memref<2304x2304xf32>)
  return
}

// CHECK-LABEL: func.func @mm_2560x2560x2560
// CHECK: linalg.matmul
// CHECK-SAME: tile_sizes_selected = array<i64: 256, 512, 16>
func.func @mm_2560x2560x2560(%A: memref<2560x2560xf32>, %B: memref<2560x2560xf32>, %C: memref<2560x2560xf32>) {
  linalg.matmul ins(%A, %B : memref<2560x2560xf32>, memref<2560x2560xf32>)
                outs(%C : memref<2560x2560xf32>)
  return
}

// CHECK-LABEL: func.func @mm_4096x1024x4096
// CHECK: linalg.matmul
// CHECK-SAME: tile_sizes_selected = array<i64: 256, 512, 8>
func.func @mm_4096x1024x4096(%A: memref<4096x1024xf32>, %B: memref<1024x4096xf32>, %C: memref<4096x4096xf32>) {
  linalg.matmul ins(%A, %B : memref<4096x1024xf32>, memref<1024x4096xf32>)
                outs(%C : memref<4096x4096xf32>)
  return
}

// CHECK-LABEL: func.func @mm_1024x4096x4096
// CHECK: linalg.matmul
// CHECK-SAME: tile_sizes_selected = array<i64: 256, 512, 8>
func.func @mm_1024x4096x4096(%A: memref<1024x4096xf32>, %B: memref<4096x4096xf32>, %C: memref<1024x4096xf32>) {
  linalg.matmul ins(%A, %B : memref<1024x4096xf32>, memref<4096x4096xf32>)
                outs(%C : memref<1024x4096xf32>)
  return
}

