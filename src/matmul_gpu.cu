#include "matmul_gpu.cuh"
#include "utils.h"

__global__ void warmup_kernel() {
    // no-op
}

// ============================================================================
// Naive kernels
// ============================================================================

__global__ void matmul_naive(const float* __restrict__ A,
                             const float* __restrict__ B,
                             float* __restrict__ C, int N) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < N && col < N) {
        float sum = 0.0f;
        for (int k = 0; k < N; ++k) {
            sum += A[row * N + k] * B[k * N + col];
        }
        C[row * N + col] = sum;
    }
}

// Swap the role of x/y indices so that the contiguous warp dimension
// (threadIdx.x) is mapped to the row, not the column. With row-major C,
// adjacent warp lanes now write strided memory locations → no coalescing.
__global__ void matmul_naive_bad_coalesce(const float* __restrict__ A,
                                          const float* __restrict__ B,
                                          float* __restrict__ C, int N) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y * blockDim.y + threadIdx.y;
    if (row < N && col < N) {
        float sum = 0.0f;
        for (int k = 0; k < N; ++k) {
            sum += A[row * N + k] * B[k * N + col];
        }
        C[row * N + col] = sum;
    }
}

// ============================================================================
// Tiled kernels (dynamic shared memory)
// ============================================================================

__global__ void matmul_tiled(const float* __restrict__ A,
                             const float* __restrict__ B,
                             float* __restrict__ C, int N, int TILE) {
    extern __shared__ float smem[];
    float* As = smem;
    float* Bs = smem + TILE * TILE;

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int row = blockIdx.y * TILE + ty;
    int col = blockIdx.x * TILE + tx;

    float acc = 0.0f;
    int num_tiles = (N + TILE - 1) / TILE;

    for (int t = 0; t < num_tiles; ++t) {
        int a_col = t * TILE + tx;
        int b_row = t * TILE + ty;

        As[ty * TILE + tx] = (row < N && a_col < N) ? A[row * N + a_col] : 0.0f;
        Bs[ty * TILE + tx] = (b_row < N && col < N) ? B[b_row * N + col] : 0.0f;

        __syncthreads();

        #pragma unroll
        for (int k = 0; k < TILE; ++k) {
            acc += As[ty * TILE + k] * Bs[k * TILE + tx];
        }

        __syncthreads();
    }

    if (row < N && col < N) {
        C[row * N + col] = acc;
    }
}

// +1 column padding: row stride becomes TILE+1 to break bank-conflict
// patterns on warp-wide column access at TILE=32.
__global__ void matmul_tiled_padded(const float* __restrict__ A,
                                    const float* __restrict__ B,
                                    float* __restrict__ C, int N, int TILE) {
    extern __shared__ float smem[];
    const int STRIDE = TILE + 1;
    float* As = smem;
    float* Bs = smem + TILE * STRIDE;

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int row = blockIdx.y * TILE + ty;
    int col = blockIdx.x * TILE + tx;

    float acc = 0.0f;
    int num_tiles = (N + TILE - 1) / TILE;

    for (int t = 0; t < num_tiles; ++t) {
        int a_col = t * TILE + tx;
        int b_row = t * TILE + ty;

        As[ty * STRIDE + tx] = (row < N && a_col < N) ? A[row * N + a_col] : 0.0f;
        Bs[ty * STRIDE + tx] = (b_row < N && col < N) ? B[b_row * N + col] : 0.0f;

        __syncthreads();

        #pragma unroll
        for (int k = 0; k < TILE; ++k) {
            acc += As[ty * STRIDE + k] * Bs[k * STRIDE + tx];
        }

        __syncthreads();
    }

    if (row < N && col < N) {
        C[row * N + col] = acc;
    }
}

// Same as matmul_tiled but without __restrict__ on the pointer arguments.
__global__ void matmul_tiled_no_restrict(const float* A, const float* B,
                                         float* C, int N, int TILE) {
    extern __shared__ float smem[];
    float* As = smem;
    float* Bs = smem + TILE * TILE;

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int row = blockIdx.y * TILE + ty;
    int col = blockIdx.x * TILE + tx;

    float acc = 0.0f;
    int num_tiles = (N + TILE - 1) / TILE;

    for (int t = 0; t < num_tiles; ++t) {
        int a_col = t * TILE + tx;
        int b_row = t * TILE + ty;

        As[ty * TILE + tx] = (row < N && a_col < N) ? A[row * N + a_col] : 0.0f;
        Bs[ty * TILE + tx] = (b_row < N && col < N) ? B[b_row * N + col] : 0.0f;

        __syncthreads();

        #pragma unroll
        for (int k = 0; k < TILE; ++k) {
            acc += As[ty * TILE + k] * Bs[k * TILE + tx];
        }

        __syncthreads();
    }

    if (row < N && col < N) {
        C[row * N + col] = acc;
    }
}

// Same as matmul_tiled but the inner k loop has no #pragma unroll.
__global__ void matmul_tiled_no_unroll(const float* __restrict__ A,
                                       const float* __restrict__ B,
                                       float* __restrict__ C, int N, int TILE) {
    extern __shared__ float smem[];
    float* As = smem;
    float* Bs = smem + TILE * TILE;

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int row = blockIdx.y * TILE + ty;
    int col = blockIdx.x * TILE + tx;

    float acc = 0.0f;
    int num_tiles = (N + TILE - 1) / TILE;

    for (int t = 0; t < num_tiles; ++t) {
        int a_col = t * TILE + tx;
        int b_row = t * TILE + ty;

        As[ty * TILE + tx] = (row < N && a_col < N) ? A[row * N + a_col] : 0.0f;
        Bs[ty * TILE + tx] = (b_row < N && col < N) ? B[b_row * N + col] : 0.0f;

        __syncthreads();

        for (int k = 0; k < TILE; ++k) {
            acc += As[ty * TILE + k] * Bs[k * TILE + tx];
        }

        __syncthreads();
    }

    if (row < N && col < N) {
        C[row * N + col] = acc;
    }
}

// ============================================================================
// Host launch wrappers
// ============================================================================

void run_warmup() {
    warmup_kernel<<<1, 1>>>();
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
}

// Generic naive launcher (selects between matmul_naive and matmul_naive_bad_coalesce).
static float launch_naive_kernel(const float* dA, const float* dB, float* dC, int N,
                                 int block_x, int block_y, bool bad_coalesce) {
    dim3 block(block_x, block_y);
    dim3 grid((N + block_x - 1) / block_x, (N + block_y - 1) / block_y);

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    CUDA_CHECK(cudaEventRecord(start));
    if (bad_coalesce) {
        matmul_naive_bad_coalesce<<<grid, block>>>(dA, dB, dC, N);
    } else {
        matmul_naive<<<grid, block>>>(dA, dB, dC, N);
    }
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    CUDA_CHECK(cudaGetLastError());

    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    return ms;
}

float launch_naive(const float* dA, const float* dB, float* dC, int N,
                   int block_x, int block_y) {
    return launch_naive_kernel(dA, dB, dC, N, block_x, block_y, false);
}

float launch_naive_bad_coalesce(const float* dA, const float* dB, float* dC, int N,
                                int block_x, int block_y) {
    return launch_naive_kernel(dA, dB, dC, N, block_x, block_y, true);
}

// Tiled launcher template (selects variant by tag).
enum class TiledVariant { Base, Padded, NoRestrict, NoUnroll };

static float launch_tiled_kernel(const float* dA, const float* dB, float* dC, int N,
                                 int TILE, TiledVariant variant) {
    dim3 block(TILE, TILE);
    dim3 grid((N + TILE - 1) / TILE, (N + TILE - 1) / TILE);
    size_t shmem_bytes = 0;
    if (variant == TiledVariant::Padded) {
        shmem_bytes = 2 * TILE * (TILE + 1) * sizeof(float);
    } else {
        shmem_bytes = 2 * TILE * TILE * sizeof(float);
    }

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    CUDA_CHECK(cudaEventRecord(start));
    switch (variant) {
        case TiledVariant::Base:
            matmul_tiled<<<grid, block, shmem_bytes>>>(dA, dB, dC, N, TILE);
            break;
        case TiledVariant::Padded:
            matmul_tiled_padded<<<grid, block, shmem_bytes>>>(dA, dB, dC, N, TILE);
            break;
        case TiledVariant::NoRestrict:
            matmul_tiled_no_restrict<<<grid, block, shmem_bytes>>>(dA, dB, dC, N, TILE);
            break;
        case TiledVariant::NoUnroll:
            matmul_tiled_no_unroll<<<grid, block, shmem_bytes>>>(dA, dB, dC, N, TILE);
            break;
    }
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    CUDA_CHECK(cudaGetLastError());

    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    return ms;
}

float launch_tiled(const float* dA, const float* dB, float* dC, int N, int TILE) {
    return launch_tiled_kernel(dA, dB, dC, N, TILE, TiledVariant::Base);
}

float launch_tiled_padded(const float* dA, const float* dB, float* dC, int N, int TILE) {
    return launch_tiled_kernel(dA, dB, dC, N, TILE, TiledVariant::Padded);
}

float launch_tiled_no_restrict(const float* dA, const float* dB, float* dC, int N, int TILE) {
    return launch_tiled_kernel(dA, dB, dC, N, TILE, TiledVariant::NoRestrict);
}

float launch_tiled_no_unroll(const float* dA, const float* dB, float* dC, int N, int TILE) {
    return launch_tiled_kernel(dA, dB, dC, N, TILE, TiledVariant::NoUnroll);
}

// ============================================================================
// Occupancy / D2D bandwidth
// ============================================================================

int query_occupancy_naive(int block_x, int block_y, double* out_pct) {
    int threads = block_x * block_y;
    if (threads <= 0 || threads > 1024) {
        if (out_pct) *out_pct = -1.0;
        return -1;
    }
    int blocks = 0;
    cudaError_t e = cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &blocks, matmul_naive, threads, 0);
    if (e != cudaSuccess) {
        if (out_pct) *out_pct = -1.0;
        return -1;
    }
    if (out_pct) {
        cudaDeviceProp prop;
        cudaGetDeviceProperties(&prop, 0);
        *out_pct = 100.0 * blocks * threads / static_cast<double>(prop.maxThreadsPerMultiProcessor);
    }
    return blocks;
}

int query_occupancy_tiled(int TILE, double* out_pct) {
    int threads = TILE * TILE;
    if (threads <= 0 || threads > 1024) {
        if (out_pct) *out_pct = -1.0;
        return -1;
    }
    size_t shmem = 2 * TILE * TILE * sizeof(float);
    int blocks = 0;
    cudaError_t e = cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &blocks, matmul_tiled, threads, shmem);
    if (e != cudaSuccess) {
        if (out_pct) *out_pct = -1.0;
        return -1;
    }
    if (out_pct) {
        cudaDeviceProp prop;
        cudaGetDeviceProperties(&prop, 0);
        *out_pct = 100.0 * blocks * threads / static_cast<double>(prop.maxThreadsPerMultiProcessor);
    }
    return blocks;
}

Stats measure_d2d_bandwidth(size_t bytes, int repeats, std::vector<double>* out_gbps) {
    float* d_src = nullptr;
    float* d_dst = nullptr;
    CUDA_CHECK(cudaMalloc(&d_src, bytes));
    CUDA_CHECK(cudaMalloc(&d_dst, bytes));
    // Warm up (not timed)
    CUDA_CHECK(cudaMemcpy(d_dst, d_src, bytes, cudaMemcpyDeviceToDevice));
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t ev_start, ev_stop;
    CUDA_CHECK(cudaEventCreate(&ev_start));
    CUDA_CHECK(cudaEventCreate(&ev_stop));

    // Each D2D memcpy of `bytes` moves 2*bytes (read + write).
    const double gbytes = 2.0 * static_cast<double>(bytes) / (1024.0 * 1024.0 * 1024.0);

    // Time each copy individually so we keep a per-iteration GB/s distribution.
    std::vector<double> gbps;
    gbps.reserve(repeats);
    for (int i = 0; i < repeats; ++i) {
        CUDA_CHECK(cudaEventRecord(ev_start));
        CUDA_CHECK(cudaMemcpy(d_dst, d_src, bytes, cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaEventRecord(ev_stop));
        CUDA_CHECK(cudaEventSynchronize(ev_stop));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev_start, ev_stop));
        if (ms > 0.0f) gbps.push_back(gbytes / (ms / 1000.0));
    }
    CUDA_CHECK(cudaEventDestroy(ev_start));
    CUDA_CHECK(cudaEventDestroy(ev_stop));
    CUDA_CHECK(cudaFree(d_src));
    CUDA_CHECK(cudaFree(d_dst));

    // drop-first to discard the first (cold) timed copy.
    if (gbps.size() > 1) gbps.erase(gbps.begin());
    Stats s = compute_stats(gbps);
    if (out_gbps) *out_gbps = gbps;
    return s;
}
