# Out-of-tree build of tile-opt against the installed LLVM/MLIR 19.
#
#   cmake -S pass -B pass/build -G Ninja \
#         -DMLIR_DIR=/usr/lib/llvm-19/lib/cmake/mlir \
#         -DCMAKE_C_COMPILER=clang-19 -DCMAKE_CXX_COMPILER=clang++-19
#   ninja -C pass/build
#
# Produces pass/build/bin/tile-opt and pass/build/bin/model-check.

cmake_minimum_required(VERSION 3.20)
project(tile-select LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(MLIR REQUIRED CONFIG)
message(STATUS "Using MLIRConfig.cmake in: ${MLIR_DIR}")
message(STATUS "Using LLVMConfig.cmake in: ${LLVM_DIR}")

set(LLVM_RUNTIME_OUTPUT_INTDIR ${CMAKE_BINARY_DIR}/bin)
set(LLVM_LIBRARY_OUTPUT_INTDIR ${CMAKE_BINARY_DIR}/lib)
list(APPEND CMAKE_MODULE_PATH "${MLIR_CMAKE_DIR}" "${LLVM_CMAKE_DIR}")
include(TableGen)
include(AddLLVM)
include(AddMLIR)
include(HandleLLVMOptions)

include_directories(SYSTEM ${LLVM_INCLUDE_DIRS} ${MLIR_INCLUDE_DIRS})
include_directories(${CMAKE_CURRENT_SOURCE_DIR})
separate_arguments(LLVM_DEFINITIONS_LIST NATIVE_COMMAND ${LLVM_DEFINITIONS})
add_definitions(${LLVM_DEFINITIONS_LIST})

# The model itself: plain C++, no MLIR.
add_library(TileSizeModel STATIC TileSizeModel.cpp)

# model-check: prints the model's picks, to compare with scripts/model.py.
add_llvm_executable(model-check PARTIAL_SOURCES_INTENDED model_check.cpp)
target_link_libraries(model-check PRIVATE TileSizeModel)

# tile-opt: mlir-opt plus --select-tile-sizes.
get_property(dialect_libs GLOBAL PROPERTY MLIR_DIALECT_LIBS)
get_property(conversion_libs GLOBAL PROPERTY MLIR_CONVERSION_LIBS)
add_llvm_executable(tile-opt PARTIAL_SOURCES_INTENDED tile-opt.cpp SelectTileSizes.cpp)
llvm_update_compile_flags(tile-opt)
target_link_libraries(tile-opt PRIVATE
  TileSizeModel
  ${dialect_libs}
  ${conversion_libs}
  MLIROptLib
  MLIRLinalgTransforms
  MLIRSCFTransforms
  MLIRPass
  MLIRIR
  MLIRSupport)
mlir_check_all_link_libraries(tile-opt)
