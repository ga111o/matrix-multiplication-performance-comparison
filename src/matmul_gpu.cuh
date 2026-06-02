#ifndef MATMUL_GPU_CUH
#define MATMUL_GPU_CUH

#include <cuda_runtime.h>
#include <vector>

#include "utils.h"

__global__ void warmup_kernel();

// ----- Naive family -----
__global__ void matmul_naive(const float* __restrict__ A,
                             const float* __restrict__ B,
                             float* __restrict__ C, int N);

// row/col swapped: warps now traverse along rows instead of columns,
// breaking global-memory coalescing.
__global__ void matmul_naive_bad_coalesce(const float* __restrict__ A,
                                          const float* __restrict__ B,
                                          float* __restrict__ C, int N);

// ----- Tiled family (dynamic shared memory) -----
__global__ void matmul_tiled(const float* __restrict__ A,
                             const float* __restrict__ B,
                             float* __restrict__ C, int N, int TILE);

// +1 column padding to break the 32-bank stride pattern at TILE=32.
__global__ void matmul_tiled_padded(const float* __restrict__ A,
                                    const float* __restrict__ B,
                                    float* __restrict__ C, int N, int TILE);

// No __restrict__ on pointers — compiler must assume potential aliasing.
__global__ void matmul_tiled_no_restrict(const float* A, const float* B,
                                         float* C, int N, int TILE);

// Inner accumulation loop without #pragma unroll.
__global__ void matmul_tiled_no_unroll(const float* __restrict__ A,
                                       const float* __restrict__ B,
                                       float* __restrict__ C, int N, int TILE);

// ----- Host launch wrappers (return kernel-only ms via cudaEvent) -----
float launch_naive(const float* dA, const float* dB, float* dC, int N,
                   int block_x, int block_y);

float launch_naive_bad_coalesce(const float* dA, const float* dB, float* dC, int N,
                                int block_x, int block_y);

float launch_tiled(const float* dA, const float* dB, float* dC, int N, int TILE);

float launch_tiled_padded(const float* dA, const float* dB, float* dC, int N, int TILE);

float launch_tiled_no_restrict(const float* dA, const float* dB, float* dC, int N, int TILE);

float launch_tiled_no_unroll(const float* dA, const float* dB, float* dC, int N, int TILE);

void run_warmup();

// Occupancy query — wraps cudaOccupancyMaxActiveBlocksPerMultiprocessor.
// Returns active blocks per SM; writes occupancy_pct (0..100) if `out_pct`
// is non-null. Returns -1 on failure (e.g. invalid block config).
int query_occupancy_naive(int block_x, int block_y, double* out_pct);
int query_occupancy_tiled(int TILE, double* out_pct);

// D2D bandwidth measured via cudaMemcpyDeviceToDevice on a `bytes`-sized buffer.
// Each copy is timed with its own event pair (warmup 1 copy + drop-first), so the
// returned Stats carries the per-copy GB/s distribution (mean/std/IQR/GESD). If
// `out_gbps` is non-null it receives the kept per-copy GB/s samples.
Stats measure_d2d_bandwidth(size_t bytes, int repeats, std::vector<double>* out_gbps = nullptr);

#endif
