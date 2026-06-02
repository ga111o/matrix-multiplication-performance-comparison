#include "matmul_advanced.cuh"
#include "utils.h"

#include <chrono>
#include <vector>

#include <cuda_fp16.h>
#include <mma.h>
#include <cuda_pipeline_primitives.h>

using namespace nvcuda;

// ============================================================================
// Small host helpers
// ============================================================================

static int round_up(int x, int m) { return ((x + m - 1) / m) * m; }

// RAII-free cudaEvent timing helper: returns elapsed ms between record points.
struct KernelTimer {
    cudaEvent_t start, stop;
    KernelTimer() {
        CUDA_CHECK(cudaEventCreate(&start));
        CUDA_CHECK(cudaEventCreate(&stop));
    }
    ~KernelTimer() {
        cudaEventDestroy(start);
        cudaEventDestroy(stop);
    }
    void begin() { CUDA_CHECK(cudaEventRecord(start)); }
    float end() {
        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));
        CUDA_CHECK(cudaGetLastError());
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
        return ms;
    }
};

// ============================================================================
// 1. Register-level tiling (pure FP32)
//    Block tile BM×BN, depth BK; each thread accumulates a TM×TN micro-tile in
//    registers. Threads/block = (BM/TM)*(BN/TN). Arbitrary-N boundary guards on
//    both cooperative load (OOB → 0) and final store (OOB → skip).
// ============================================================================

template <int BM, int BN, int BK, int TM, int TN>
__global__ void reg_tiled_kernel(const float* __restrict__ A,
                                 const float* __restrict__ B,
                                 float* __restrict__ C, int N) {
    constexpr int NT = (BM / TM) * (BN / TN);
    const int blockRow = blockIdx.y * BM;
    const int blockCol = blockIdx.x * BN;
    const int threadCol = threadIdx.x % (BN / TN);
    const int threadRow = threadIdx.x / (BN / TN);

    __shared__ float As[BM * BK];
    __shared__ float Bs[BK * BN];

    float acc[TM * TN];
    #pragma unroll
    for (int i = 0; i < TM * TN; ++i) acc[i] = 0.0f;
    float regM[TM];
    float regN[TN];

    const int innerRowA = threadIdx.x / BK;
    const int innerColA = threadIdx.x % BK;
    constexpr int strideA = NT / BK;
    const int innerRowB = threadIdx.x / BN;
    const int innerColB = threadIdx.x % BN;
    constexpr int strideB = NT / BN;

    const int numTiles = (N + BK - 1) / BK;
    for (int t = 0; t < numTiles; ++t) {
        const int kBase = t * BK;
        #pragma unroll
        for (int o = 0; o < BM; o += strideA) {
            int r = innerRowA + o;
            int gr = blockRow + r;
            int gc = kBase + innerColA;
            As[r * BK + innerColA] = (gr < N && gc < N) ? A[gr * N + gc] : 0.0f;
        }
        #pragma unroll
        for (int o = 0; o < BK; o += strideB) {
            int r = innerRowB + o;
            int gr = kBase + r;
            int gc = blockCol + innerColB;
            Bs[r * BN + innerColB] = (gr < N && gc < N) ? B[gr * N + gc] : 0.0f;
        }
        __syncthreads();

        #pragma unroll
        for (int dot = 0; dot < BK; ++dot) {
            #pragma unroll
            for (int i = 0; i < TM; ++i) regM[i] = As[(threadRow * TM + i) * BK + dot];
            #pragma unroll
            for (int j = 0; j < TN; ++j) regN[j] = Bs[dot * BN + threadCol * TN + j];
            #pragma unroll
            for (int i = 0; i < TM; ++i)
                #pragma unroll
                for (int j = 0; j < TN; ++j)
                    acc[i * TN + j] += regM[i] * regN[j];
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < TM; ++i)
        #pragma unroll
        for (int j = 0; j < TN; ++j) {
            int gr = blockRow + threadRow * TM + i;
            int gc = blockCol + threadCol * TN + j;
            if (gr < N && gc < N) C[gr * N + gc] = acc[i * TN + j];
        }
}

// Double-buffered variant: shared-memory ping-pong, next K-tile prefetched with
// cp.async (sm_80+) so the global→shared latency overlaps the current compute.
template <int BM, int BN, int BK, int TM, int TN>
__global__ void reg_tiled_db_kernel(const float* __restrict__ A,
                                    const float* __restrict__ B,
                                    float* __restrict__ C, int N) {
    constexpr int NT = (BM / TM) * (BN / TN);
    const int blockRow = blockIdx.y * BM;
    const int blockCol = blockIdx.x * BN;
    const int threadCol = threadIdx.x % (BN / TN);
    const int threadRow = threadIdx.x / (BN / TN);

    __shared__ float As[2][BM * BK];
    __shared__ float Bs[2][BK * BN];

    float acc[TM * TN];
    #pragma unroll
    for (int i = 0; i < TM * TN; ++i) acc[i] = 0.0f;
    float regM[TM];
    float regN[TN];

    const int innerRowA = threadIdx.x / BK;
    const int innerColA = threadIdx.x % BK;
    constexpr int strideA = NT / BK;
    const int innerRowB = threadIdx.x / BN;
    const int innerColB = threadIdx.x % BN;
    constexpr int strideB = NT / BN;

    const int numTiles = (N + BK - 1) / BK;

#if __CUDA_ARCH__ >= 800
    auto load_async = [&](int buf, int tileIdx) {
        const int kBase = tileIdx * BK;
        #pragma unroll
        for (int o = 0; o < BM; o += strideA) {
            int r = innerRowA + o;
            int gr = blockRow + r;
            int gc = kBase + innerColA;
            float* dst = &As[buf][r * BK + innerColA];
            if (gr < N && gc < N) __pipeline_memcpy_async(dst, &A[gr * N + gc], 4);
            else                  *dst = 0.0f;
        }
        #pragma unroll
        for (int o = 0; o < BK; o += strideB) {
            int r = innerRowB + o;
            int gr = kBase + r;
            int gc = blockCol + innerColB;
            float* dst = &Bs[buf][r * BN + innerColB];
            if (gr < N && gc < N) __pipeline_memcpy_async(dst, &B[gr * N + gc], 4);
            else                  *dst = 0.0f;
        }
        __pipeline_commit();
    };

    load_async(0, 0);
    for (int t = 0; t < numTiles; ++t) {
        const int cur = t & 1;
        // Drain the (single) in-flight group for the tile we are about to use,
        // then publish it to all threads. The barrier also guarantees every
        // thread has finished reading the buffer we are about to overwrite.
        __pipeline_wait_prior(0);
        __syncthreads();
        if (t + 1 < numTiles) load_async((t + 1) & 1, t + 1);

        #pragma unroll
        for (int dot = 0; dot < BK; ++dot) {
            #pragma unroll
            for (int i = 0; i < TM; ++i) regM[i] = As[cur][(threadRow * TM + i) * BK + dot];
            #pragma unroll
            for (int j = 0; j < TN; ++j) regN[j] = Bs[cur][dot * BN + threadCol * TN + j];
            #pragma unroll
            for (int i = 0; i < TM; ++i)
                #pragma unroll
                for (int j = 0; j < TN; ++j)
                    acc[i * TN + j] += regM[i] * regN[j];
        }
    }
#else
    // Synchronous single-buffer fallback for pre-Ampere (no cp.async).
    for (int t = 0; t < numTiles; ++t) {
        const int kBase = t * BK;
        #pragma unroll
        for (int o = 0; o < BM; o += strideA) {
            int r = innerRowA + o; int gr = blockRow + r; int gc = kBase + innerColA;
            As[0][r * BK + innerColA] = (gr < N && gc < N) ? A[gr * N + gc] : 0.0f;
        }
        #pragma unroll
        for (int o = 0; o < BK; o += strideB) {
            int r = innerRowB + o; int gr = kBase + r; int gc = blockCol + innerColB;
            Bs[0][r * BN + innerColB] = (gr < N && gc < N) ? B[gr * N + gc] : 0.0f;
        }
        __syncthreads();
        #pragma unroll
        for (int dot = 0; dot < BK; ++dot) {
            #pragma unroll
            for (int i = 0; i < TM; ++i) regM[i] = As[0][(threadRow * TM + i) * BK + dot];
            #pragma unroll
            for (int j = 0; j < TN; ++j) regN[j] = Bs[0][dot * BN + threadCol * TN + j];
            #pragma unroll
            for (int i = 0; i < TM; ++i)
                #pragma unroll
                for (int j = 0; j < TN; ++j)
                    acc[i * TN + j] += regM[i] * regN[j];
        }
        __syncthreads();
    }
#endif

    #pragma unroll
    for (int i = 0; i < TM; ++i)
        #pragma unroll
        for (int j = 0; j < TN; ++j) {
            int gr = blockRow + threadRow * TM + i;
            int gc = blockCol + threadCol * TN + j;
            if (gr < N && gc < N) C[gr * N + gc] = acc[i * TN + j];
        }
}

template <int BM, int BN, int BK, int TM, int TN, bool DB>
static float launch_reg_tiled_impl(const float* dA, const float* dB, float* dC, int N) {
    constexpr int NT = (BM / TM) * (BN / TN);
    dim3 grid((N + BN - 1) / BN, (N + BM - 1) / BM);
    dim3 block(NT);
    KernelTimer tm;
    tm.begin();
    if (DB) reg_tiled_db_kernel<BM, BN, BK, TM, TN><<<grid, block>>>(dA, dB, dC, N);
    else    reg_tiled_kernel   <BM, BN, BK, TM, TN><<<grid, block>>>(dA, dB, dC, N);
    return tm.end();
}

float launch_reg_tiled(const float* dA, const float* dB, float* dC, int N, int config) {
    if (config == 1) return launch_reg_tiled_impl<128, 128, 8, 8, 8, false>(dA, dB, dC, N);
    return launch_reg_tiled_impl<64, 64, 16, 4, 4, false>(dA, dB, dC, N);
}

float launch_reg_tiled_db(const float* dA, const float* dB, float* dC, int N, int config) {
    if (config == 1) return launch_reg_tiled_impl<128, 128, 8, 8, 8, true>(dA, dB, dC, N);
    return launch_reg_tiled_impl<64, 64, 16, 4, 4, true>(dA, dB, dC, N);
}

int query_occupancy_reg_tiled(int config, int is_db, double* out_pct) {
    int threads = 256; // both configs use 256 threads/block
    int blocks = 0;
    cudaError_t e;
    if (config == 1) {
        e = is_db
            ? cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, reg_tiled_db_kernel<128,128,8,8,8>, threads, 0)
            : cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, reg_tiled_kernel<128,128,8,8,8>, threads, 0);
    } else {
        e = is_db
            ? cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, reg_tiled_db_kernel<64,64,16,4,4>, threads, 0)
            : cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, reg_tiled_kernel<64,64,16,4,4>, threads, 0);
    }
    if (e != cudaSuccess) { if (out_pct) *out_pct = -1.0; return -1; }
    if (out_pct) {
        cudaDeviceProp prop;
        cudaGetDeviceProperties(&prop, 0);
        *out_pct = 100.0 * blocks * threads / static_cast<double>(prop.maxThreadsPerMultiProcessor);
    }
    return blocks;
}

// ============================================================================
// 2. Tensor Core kernels (WMMA). Inputs padded to a multiple of 32 so the
//    32×32 (2×2-warp) block tiling never needs a partial-fragment guard.
// ============================================================================

// Both WMMA kernels stage a 32×BK (A) and BK×32 (B) tile through shared memory
// each K-step so the four warps reuse global loads (2× reuse) and the per-warp
// fragment loads hit shared memory instead of streaming from global. Block =
// 128 threads (4 warps, 2×2) → 32×32 output tile. Inputs are padded to a
// multiple of 32, so every cooperative load is in-bounds.
#define WMMA_BM 32
#define WMMA_BN 32
#define WMMA_BK 32

__global__ void wmma_tf32_kernel(const float* __restrict__ A,
                                 const float* __restrict__ B,
                                 float* __restrict__ C, int Npad) {
#if __CUDA_ARCH__ >= 800
    __shared__ float As[WMMA_BM * WMMA_BK];
    __shared__ float Bs[WMMA_BK * WMMA_BN];
    const int blockRow = blockIdx.y * WMMA_BM;
    const int blockCol = blockIdx.x * WMMA_BN;
    const int warpId = threadIdx.x / warpSize;
    const int warpRow = warpId / 2;
    const int warpCol = warpId % 2;

    wmma::fragment<wmma::accumulator, 16, 16, 8, float> c_frag;
    wmma::fill_fragment(c_frag, 0.0f);

    for (int kk = 0; kk < Npad; kk += WMMA_BK) {
        for (int idx = threadIdx.x; idx < WMMA_BM * WMMA_BK; idx += blockDim.x) {
            int r = idx / WMMA_BK, c = idx % WMMA_BK;
            As[idx] = A[(blockRow + r) * Npad + kk + c];
        }
        for (int idx = threadIdx.x; idx < WMMA_BK * WMMA_BN; idx += blockDim.x) {
            int r = idx / WMMA_BN, c = idx % WMMA_BN;
            Bs[idx] = B[(kk + r) * Npad + blockCol + c];
        }
        __syncthreads();

        wmma::fragment<wmma::matrix_a, 16, 16, 8, wmma::precision::tf32, wmma::row_major> a_frag;
        wmma::fragment<wmma::matrix_b, 16, 16, 8, wmma::precision::tf32, wmma::row_major> b_frag;
        #pragma unroll
        for (int kf = 0; kf < WMMA_BK; kf += 8) {
            wmma::load_matrix_sync(a_frag, &As[(warpRow * 16) * WMMA_BK + kf], WMMA_BK);
            wmma::load_matrix_sync(b_frag, &Bs[kf * WMMA_BN + warpCol * 16], WMMA_BN);
            #pragma unroll
            for (int i = 0; i < a_frag.num_elements; ++i) a_frag.x[i] = wmma::__float_to_tf32(a_frag.x[i]);
            #pragma unroll
            for (int i = 0; i < b_frag.num_elements; ++i) b_frag.x[i] = wmma::__float_to_tf32(b_frag.x[i]);
            wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
        }
        __syncthreads();
    }
    int cRow = blockRow + warpRow * 16;
    int cCol = blockCol + warpCol * 16;
    wmma::store_matrix_sync(C + cRow * Npad + cCol, c_frag, Npad, wmma::mem_row_major);
#else
    (void)A; (void)B; (void)C; (void)Npad;
#endif
}

__global__ void wmma_fp16_kernel(const __half* __restrict__ A,
                                 const __half* __restrict__ B,
                                 float* __restrict__ C, int Npad) {
#if __CUDA_ARCH__ >= 700
    __shared__ __half As[WMMA_BM * WMMA_BK];
    __shared__ __half Bs[WMMA_BK * WMMA_BN];
    const int blockRow = blockIdx.y * WMMA_BM;
    const int blockCol = blockIdx.x * WMMA_BN;
    const int warpId = threadIdx.x / warpSize;
    const int warpRow = warpId / 2;
    const int warpCol = warpId % 2;

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
    wmma::fill_fragment(c_frag, 0.0f);

    for (int kk = 0; kk < Npad; kk += WMMA_BK) {
        for (int idx = threadIdx.x; idx < WMMA_BM * WMMA_BK; idx += blockDim.x) {
            int r = idx / WMMA_BK, c = idx % WMMA_BK;
            As[idx] = A[(blockRow + r) * Npad + kk + c];
        }
        for (int idx = threadIdx.x; idx < WMMA_BK * WMMA_BN; idx += blockDim.x) {
            int r = idx / WMMA_BN, c = idx % WMMA_BN;
            Bs[idx] = B[(kk + r) * Npad + blockCol + c];
        }
        __syncthreads();

        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a_frag;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> b_frag;
        #pragma unroll
        for (int kf = 0; kf < WMMA_BK; kf += 16) {
            wmma::load_matrix_sync(a_frag, &As[(warpRow * 16) * WMMA_BK + kf], WMMA_BK);
            wmma::load_matrix_sync(b_frag, &Bs[kf * WMMA_BN + warpCol * 16], WMMA_BN);
            wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
        }
        __syncthreads();
    }
    int cRow = blockRow + warpRow * 16;
    int cCol = blockCol + warpCol * 16;
    wmma::store_matrix_sync(C + cRow * Npad + cCol, c_frag, Npad, wmma::mem_row_major);
#else
    (void)A; (void)B; (void)C; (void)Npad;
#endif
}

// Convert float (N×N) → half written into a padded (Npad×Npad) buffer that the
// caller has already zeroed, so the padding region stays +0.0h.
__global__ void f32_to_f16_pad_kernel(const float* __restrict__ src, __half* __restrict__ dst,
                                      int N, int Npad) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    if (i < N && j < N) dst[i * Npad + j] = __float2half(src[i * N + j]);
}

float launch_wmma_tf32(const float* dA, const float* dB, float* dC, int N) {
    const int Np = round_up(N, 32);
    const size_t pbytes = static_cast<size_t>(Np) * Np * sizeof(float);
    float *dAp, *dBp, *dCp;
    CUDA_CHECK(cudaMalloc(&dAp, pbytes));
    CUDA_CHECK(cudaMalloc(&dBp, pbytes));
    CUDA_CHECK(cudaMalloc(&dCp, pbytes));
    CUDA_CHECK(cudaMemset(dAp, 0, pbytes));
    CUDA_CHECK(cudaMemset(dBp, 0, pbytes));
    CUDA_CHECK(cudaMemset(dCp, 0, pbytes));
    CUDA_CHECK(cudaMemcpy2D(dAp, Np * sizeof(float), dA, N * sizeof(float),
                            N * sizeof(float), N, cudaMemcpyDeviceToDevice));
    CUDA_CHECK(cudaMemcpy2D(dBp, Np * sizeof(float), dB, N * sizeof(float),
                            N * sizeof(float), N, cudaMemcpyDeviceToDevice));

    dim3 block(128);
    dim3 grid(Np / 32, Np / 32);
    KernelTimer tm;
    tm.begin();
    wmma_tf32_kernel<<<grid, block>>>(dAp, dBp, dCp, Np);
    float ms = tm.end();

    CUDA_CHECK(cudaMemcpy2D(dC, N * sizeof(float), dCp, Np * sizeof(float),
                            N * sizeof(float), N, cudaMemcpyDeviceToDevice));
    CUDA_CHECK(cudaFree(dAp));
    CUDA_CHECK(cudaFree(dBp));
    CUDA_CHECK(cudaFree(dCp));
    return ms;
}

float launch_wmma_fp16(const float* dA, const float* dB, float* dC, int N) {
    const int Np = round_up(N, 32);
    const size_t hbytes = static_cast<size_t>(Np) * Np * sizeof(__half);
    const size_t fbytes = static_cast<size_t>(Np) * Np * sizeof(float);
    __half *dAh, *dBh;
    float  *dCp;
    CUDA_CHECK(cudaMalloc(&dAh, hbytes));
    CUDA_CHECK(cudaMalloc(&dBh, hbytes));
    CUDA_CHECK(cudaMalloc(&dCp, fbytes));
    CUDA_CHECK(cudaMemset(dAh, 0, hbytes));
    CUDA_CHECK(cudaMemset(dBh, 0, hbytes));
    CUDA_CHECK(cudaMemset(dCp, 0, fbytes));

    dim3 cblock(16, 16);
    dim3 cgrid((N + 15) / 16, (N + 15) / 16);
    f32_to_f16_pad_kernel<<<cgrid, cblock>>>(dA, dAh, N, Np);
    f32_to_f16_pad_kernel<<<cgrid, cblock>>>(dB, dBh, N, Np);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    dim3 block(128);
    dim3 grid(Np / 32, Np / 32);
    KernelTimer tm;
    tm.begin();
    wmma_fp16_kernel<<<grid, block>>>(dAh, dBh, dCp, Np);
    float ms = tm.end();

    CUDA_CHECK(cudaMemcpy2D(dC, N * sizeof(float), dCp, Np * sizeof(float),
                            N * sizeof(float), N, cudaMemcpyDeviceToDevice));
    CUDA_CHECK(cudaFree(dAh));
    CUDA_CHECK(cudaFree(dBh));
    CUDA_CHECK(cudaFree(dCp));
    return ms;
}

// ============================================================================
// 3. cuBLAS references. cuBLAS is column-major; to obtain a row-major C=A·B we
//    swap the operands: column-major GEMM(B,A) yields (row-major) A·B.
// ============================================================================

#define CUBLAS_CHECK(x) do { cublasStatus_t s = (x); \
  if (s != CUBLAS_STATUS_SUCCESS) { \
    fprintf(stderr, "%s:%d cuBLAS error %d\n", __FILE__, __LINE__, (int)s); \
    std::exit(1); } } while (0)

float cublas_gemm_fp32(cublasHandle_t h, const float* dA, const float* dB, float* dC, int N) {
    const float alpha = 1.0f, beta = 0.0f;
    KernelTimer tm;
    tm.begin();
    CUBLAS_CHECK(cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, N, N, N, &alpha,
                              dB, CUDA_R_32F, N, dA, CUDA_R_32F, N, &beta,
                              dC, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
    return tm.end();
}

float cublas_gemm_tf32(cublasHandle_t h, const float* dA, const float* dB, float* dC, int N) {
    const float alpha = 1.0f, beta = 0.0f;
    KernelTimer tm;
    tm.begin();
    CUBLAS_CHECK(cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, N, N, N, &alpha,
                              dB, CUDA_R_32F, N, dA, CUDA_R_32F, N, &beta,
                              dC, CUDA_R_32F, N, CUBLAS_COMPUTE_32F_FAST_TF32, CUBLAS_GEMM_DEFAULT));
    return tm.end();
}

float cublas_gemm_fp16(cublasHandle_t h, const float* dA, const float* dB, float* dC, int N) {
    const size_t hbytes = static_cast<size_t>(N) * N * sizeof(__half);
    __half *dAh, *dBh;
    CUDA_CHECK(cudaMalloc(&dAh, hbytes));
    CUDA_CHECK(cudaMalloc(&dBh, hbytes));
    dim3 cblock(16, 16);
    dim3 cgrid((N + 15) / 16, (N + 15) / 16);
    f32_to_f16_pad_kernel<<<cgrid, cblock>>>(dA, dAh, N, N);
    f32_to_f16_pad_kernel<<<cgrid, cblock>>>(dB, dBh, N, N);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    const float alpha = 1.0f, beta = 0.0f; // accumulate in FP32
    KernelTimer tm;
    tm.begin();
    CUBLAS_CHECK(cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, N, N, N, &alpha,
                              dBh, CUDA_R_16F, N, dAh, CUDA_R_16F, N, &beta,
                              dC, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
    float ms = tm.end();
    CUDA_CHECK(cudaFree(dAh));
    CUDA_CHECK(cudaFree(dBh));
    return ms;
}

// ============================================================================
// 4. Async stream overlap. Row-band pipeline: B is sent once, A/C bands are
//    H2D / compute / D2H'd across nStreams. Returns end-to-end wall time.
// ============================================================================

// Band variant of matmul_tiled: A_band is bh×N, B is N×N, C_band is bh×N.
__global__ void matmul_tiled_band(const float* __restrict__ A_band,
                                  const float* __restrict__ B,
                                  float* __restrict__ C_band,
                                  int N, int bh, int TILE) {
    extern __shared__ float smem[];
    float* As = smem;
    float* Bs = smem + TILE * TILE;

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int row = blockIdx.y * TILE + ty;   // row within band
    int col = blockIdx.x * TILE + tx;   // global column

    float acc = 0.0f;
    int num_tiles = (N + TILE - 1) / TILE;
    for (int t = 0; t < num_tiles; ++t) {
        int a_col = t * TILE + tx;
        int b_row = t * TILE + ty;
        As[ty * TILE + tx] = (row < bh && a_col < N) ? A_band[row * N + a_col] : 0.0f;
        Bs[ty * TILE + tx] = (b_row < N && col < N)  ? B[b_row * N + col]      : 0.0f;
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < TILE; ++k) acc += As[ty * TILE + k] * Bs[k * TILE + tx];
        __syncthreads();
    }
    if (row < bh && col < N) C_band[row * N + col] = acc;
}

static double wall_ms(const std::chrono::steady_clock::time_point& a,
                      const std::chrono::steady_clock::time_point& b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

float run_streamed_matmul(const float* hA, const float* hB, float* hC,
                          int N, int nStreams, int TILE) {
    const size_t bytes = static_cast<size_t>(N) * N * sizeof(float);
    const size_t shmem = 2 * TILE * TILE * sizeof(float);
    float *dA, *dB, *dC;
    CUDA_CHECK(cudaMalloc(&dA, bytes));
    CUDA_CHECK(cudaMalloc(&dB, bytes));
    CUDA_CHECK(cudaMalloc(&dC, bytes));
    dim3 block(TILE, TILE);

    float result_ms = 0.0f;

    if (nStreams <= 1) {
        // Sequential baseline: full H2D → single (whole-matrix) kernel → full D2H.
        CUDA_CHECK(cudaDeviceSynchronize());
        auto t0 = std::chrono::steady_clock::now();
        CUDA_CHECK(cudaMemcpy(dA, hA, bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dB, hB, bytes, cudaMemcpyHostToDevice));
        dim3 grid((N + TILE - 1) / TILE, (N + TILE - 1) / TILE);
        matmul_tiled_band<<<grid, block, shmem>>>(dA, dB, dC, N, N, TILE);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaMemcpy(hC, dC, bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaDeviceSynchronize());
        auto t1 = std::chrono::steady_clock::now();
        result_ms = static_cast<float>(wall_ms(t0, t1));
    } else {
        std::vector<cudaStream_t> streams(nStreams);
        for (int s = 0; s < nStreams; ++s) CUDA_CHECK(cudaStreamCreate(&streams[s]));

        // ~4 bands per stream for pipelining; band height a multiple of TILE.
        int bh = round_up((N + nStreams * 4 - 1) / (nStreams * 4), TILE);
        if (bh < TILE) bh = TILE;
        int nb = (N + bh - 1) / bh;

        CUDA_CHECK(cudaDeviceSynchronize());
        auto t0 = std::chrono::steady_clock::now();

        // B once, on stream 0; gate every band kernel on its completion.
        CUDA_CHECK(cudaMemcpyAsync(dB, hB, bytes, cudaMemcpyHostToDevice, streams[0]));
        cudaEvent_t eB;
        CUDA_CHECK(cudaEventCreate(&eB));
        CUDA_CHECK(cudaEventRecord(eB, streams[0]));

        for (int b = 0; b < nb; ++b) {
            cudaStream_t st = streams[b % nStreams];
            int r0 = b * bh;
            int rows = (r0 + bh <= N) ? bh : (N - r0);
            size_t band_bytes = static_cast<size_t>(rows) * N * sizeof(float);
            CUDA_CHECK(cudaStreamWaitEvent(st, eB, 0));
            CUDA_CHECK(cudaMemcpyAsync(dA + static_cast<size_t>(r0) * N, hA + static_cast<size_t>(r0) * N,
                                       band_bytes, cudaMemcpyHostToDevice, st));
            dim3 grid((N + TILE - 1) / TILE, (rows + TILE - 1) / TILE);
            matmul_tiled_band<<<grid, block, shmem, st>>>(dA + static_cast<size_t>(r0) * N, dB,
                                                          dC + static_cast<size_t>(r0) * N, N, rows, TILE);
            CUDA_CHECK(cudaMemcpyAsync(hC + static_cast<size_t>(r0) * N, dC + static_cast<size_t>(r0) * N,
                                       band_bytes, cudaMemcpyDeviceToHost, st));
        }
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
        auto t1 = std::chrono::steady_clock::now();
        result_ms = static_cast<float>(wall_ms(t0, t1));

        CUDA_CHECK(cudaEventDestroy(eB));
        for (int s = 0; s < nStreams; ++s) CUDA_CHECK(cudaStreamDestroy(streams[s]));
    }

    CUDA_CHECK(cudaFree(dA));
    CUDA_CHECK(cudaFree(dB));
    CUDA_CHECK(cudaFree(dC));
    return result_ms;
}
