#ifndef MATMUL_ADVANCED_CUH
#define MATMUL_ADVANCED_CUH

// Out-of-scope advanced GPU optimizations (assignment §explores beyond the
// required Serial/Naive/Tiled FP32 comparison). All launch wrappers return
// kernel-only milliseconds via cudaEvent, matching matmul_gpu.cu's convention.
//
//   * launch_reg_tiled / launch_reg_tiled_db — pure FP32, register micro-tiling
//     (config 0 = BM=BN=64,BK=16,TM=TN=4 ; config 1 = BM=BN=128,BK=8,TM=TN=8).
//   * launch_wmma_tf32 / launch_wmma_fp16    — Tensor Core (sm_80+/sm_70+),
//     padded internally to a multiple of 32; GFLOPS reported on the original N.
//   * cublas_gemm_{fp32,tf32,fp16}           — vendor reference (ceiling).
//   * run_streamed_matmul                    — H2D/compute/D2H overlap, returns
//     end-to-end wall time (ms).

#include <cuda_runtime.h>
#include <cublas_v2.h>

// ----- Register-level tiling (pure FP32) -----
float launch_reg_tiled   (const float* dA, const float* dB, float* dC, int N, int config);
float launch_reg_tiled_db(const float* dA, const float* dB, float* dC, int N, int config);

// Occupancy query for the register-tiled kernels (is_db selects the
// double-buffered variant). Returns active blocks per SM, writes occupancy_pct.
int query_occupancy_reg_tiled(int config, int is_db, double* out_pct);

// ----- Tensor Core (padded internally; kernel-only ms) -----
float launch_wmma_tf32(const float* dA, const float* dB, float* dC, int N);
float launch_wmma_fp16(const float* dA, const float* dB, float* dC, int N);

// ----- cuBLAS references (row-major C=A*B via column-major arg swap) -----
float cublas_gemm_fp32(cublasHandle_t handle, const float* dA, const float* dB, float* dC, int N);
float cublas_gemm_tf32(cublasHandle_t handle, const float* dA, const float* dB, float* dC, int N);
float cublas_gemm_fp16(cublasHandle_t handle, const float* dA, const float* dB, float* dC, int N);

// ----- Async stream overlap -----
// End-to-end wall time (ms) of H2D + compute + D2H. nStreams<=1 runs the
// non-overlapped sequential baseline; nStreams>=2 pipelines A/C row-bands while
// B is transferred once. hA/hB/hC should be pinned for the overlap to be real.
float run_streamed_matmul(const float* hA, const float* hB, float* hC,
                          int N, int nStreams, int TILE);

#endif
