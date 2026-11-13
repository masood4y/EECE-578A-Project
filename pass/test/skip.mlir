// Ops the model cannot handle are left alone, with a warning.
// RUN: tile-opt --select-tile-sizes -verify-diagnostics %s

// f64 elements: the model assumes 4-byte f32.
func.func @f64(%A: memref<256x256xf64>, %B: memref<256x256xf64>, %C: memref<256x256xf64>) {
  // expected-warning @+1 {{needs static, row-major f32 memrefs}}
  linalg.matmul ins(%A, %B : memref<256x256xf64>, memref<256x256xf64>)
                outs(%C : memref<256x256xf64>)
  return
}

// Dynamic shape: the model needs M, K and N at compile time.
func.func @dynamic(%A: memref<?x256xf32>, %B: memref<256x256xf32>, %C: memref<?x256xf32>) {
  // expected-warning @+1 {{needs static, row-major f32 memrefs}}
  linalg.matmul ins(%A, %B : memref<?x256xf32>, memref<256x256xf32>)
                outs(%C : memref<?x256xf32>)
  return
}

// M = 12 is not a multiple of the 8-row register tile: no candidate.
func.func @no_tile(%A: memref<12x64xf32>, %B: memref<64x64xf32>, %C: memref<12x64xf32>) {
  // expected-warning @+1 {{no valid tile for 12x64x64}}
  linalg.matmul ins(%A, %B : memref<12x64xf32>, memref<64x64xf32>)
                outs(%C : memref<12x64xf32>)
  return
}
