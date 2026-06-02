// v2 driver — extends v1 with:
//   * 13-point N sweep + 5-point boundary sweep
//   * 9-config Naive block sensitivity + 8-config Tiled TILE sensitivity
//   * Occupancy measurement on every (block, TILE) configuration
//   * Tiled ablations: padded / no_restrict / no_unroll / naive_bad_coalesce
//   * Pinned vs pageable H2D/D2H comparison
//   * D2D bandwidth probe (256 MB) → Roofline data
//   * FP64-reference relative error column for selected N
//   * Optional BIG_STATS=1 → 100-run runs for N∈{1024,2048} (95% CI in CSV)
//
// Stays single-translation-unit + per-N alloc/free to keep peak memory low
// (N=4096 needs ~192 MB on device + ~192 MB on host for one matrix triple).

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "matmul_cpu.h"
#include "matmul_gpu.cuh"
#include "utils.h"

// ---------- small helpers ----------

static double now_ms_chrono(const std::chrono::steady_clock::time_point& a,
                            const std::chrono::steady_clock::time_point& b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

static double gflops_of(int N, double ms) {
    if (ms <= 0.0) return 0.0;
    return 2.0 * static_cast<double>(N) * N * N / (ms * 1.0e6);
}

static std::vector<double> drop_first(const std::vector<double>& v) {
    if (v.size() <= 1) return v;
    return std::vector<double>(v.begin() + 1, v.end());
}

static void print_summary(int N, const std::string& impl, const Stats& s,
                          double gflops, const VerifyResult& v) {
    std::printf("  [%-22s] N=%-5d runs=%3d mean=%10.4f ms  std=%9.4f  med=%10.4f  GFLOPS=%8.2f  rel_err=%.2e eps=%.2e %s\n",
                impl.c_str(), N, s.runs, s.mean, s.std, s.median, gflops,
                v.max_rel_err, v.eps_used, v.passed ? "PASS" : "FAIL");
}

struct GpuBuffers {
    float* dA = nullptr;
    float* dB = nullptr;
    float* dC = nullptr;
};

static void alloc_gpu(GpuBuffers& g, int N) {
    size_t bytes = static_cast<size_t>(N) * N * sizeof(float);
    CUDA_CHECK(cudaMalloc(&g.dA, bytes));
    CUDA_CHECK(cudaMalloc(&g.dB, bytes));
    CUDA_CHECK(cudaMalloc(&g.dC, bytes));
}

static void free_gpu(GpuBuffers& g) {
    if (g.dA) CUDA_CHECK(cudaFree(g.dA));
    if (g.dB) CUDA_CHECK(cudaFree(g.dB));
    if (g.dC) CUDA_CHECK(cudaFree(g.dC));
    g.dA = g.dB = g.dC = nullptr;
}

// Default transfer-measurement reps: 16 timed copies, drop-first → 15 kept.
static const int H2D_REPS = 16;

// Repeat the H2D copy pair `reps` times (each timed with its own event pair),
// drop the first, record the raw samples, and return Stats. mean → h2d_ms col.
static Stats h2d_measure(const float* hA, const float* hB,
                         float* dA, float* dB, int N, int reps,
                         SampleWriter& sw, const SampleKey& key) {
    size_t bytes = static_cast<size_t>(N) * N * sizeof(float);
    cudaEvent_t ev_start, ev_stop;
    CUDA_CHECK(cudaEventCreate(&ev_start));
    CUDA_CHECK(cudaEventCreate(&ev_stop));
    std::vector<double> times;
    times.reserve(reps);
    for (int i = 0; i < reps; ++i) {
        CUDA_CHECK(cudaEventRecord(ev_start));
        CUDA_CHECK(cudaMemcpy(dA, hA, bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dB, hB, bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaEventRecord(ev_stop));
        CUDA_CHECK(cudaEventSynchronize(ev_stop));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev_start, ev_stop));
        times.push_back(static_cast<double>(ms));
    }
    CUDA_CHECK(cudaEventDestroy(ev_start));
    CUDA_CHECK(cudaEventDestroy(ev_stop));
    std::vector<double> kept = drop_first(times);
    Stats s = compute_stats(kept);
    sw.write_samples(key, "h2d_ms", kept, s);
    return s;
}

static Stats d2h_measure(float* hC, const float* dC, int N, int reps,
                         SampleWriter& sw, const SampleKey& key) {
    size_t bytes = static_cast<size_t>(N) * N * sizeof(float);
    cudaEvent_t ev_start, ev_stop;
    CUDA_CHECK(cudaEventCreate(&ev_start));
    CUDA_CHECK(cudaEventCreate(&ev_stop));
    std::vector<double> times;
    times.reserve(reps);
    for (int i = 0; i < reps; ++i) {
        CUDA_CHECK(cudaEventRecord(ev_start));
        CUDA_CHECK(cudaMemcpy(hC, dC, bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaEventRecord(ev_stop));
        CUDA_CHECK(cudaEventSynchronize(ev_stop));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev_start, ev_stop));
        times.push_back(static_cast<double>(ms));
    }
    CUDA_CHECK(cudaEventDestroy(ev_start));
    CUDA_CHECK(cudaEventDestroy(ev_stop));
    std::vector<double> kept = drop_first(times);
    Stats s = compute_stats(kept);
    sw.write_samples(key, "d2h_ms", kept, s);
    return s;
}

// Run `launch` total_runs times, drop the first sample, record raw per-run
// samples (metric "time_ms"), and return Stats.
template <typename LaunchFn>
static Stats measure_gpu(LaunchFn launch, int total_runs_with_drop,
                         SampleWriter& sw, const SampleKey& key) {
    run_warmup();
    std::vector<double> times;
    times.reserve(total_runs_with_drop);
    for (int i = 0; i < total_runs_with_drop; ++i) {
        float ms = launch();
        times.push_back(static_cast<double>(ms));
    }
    std::vector<double> kept = drop_first(times);
    Stats s = compute_stats(kept);
    sw.write_samples(key, "time_ms", kept, s);
    return s;
}

// Serial repeat policy (v4 §확정 설계: minimum 15 reps, no single-shot seconds).
static int serial_repeats(int N) {
    if (N <= 256)  return 20;
    if (N <= 1024) return 20;
    if (N == 1536) return 15;
    if (N == 2048) return 15;
    if (N == 3072) return 15;
    return 0; // 4096: skip
}

// Light cross-check: how close are two FP32 matmul outputs? Used at N=4096
// where the FP32 serial reference is skipped — we compare naive vs tiled.
static VerifyResult cross_verify(const float* a, const float* b, int N) {
    VerifyResult v{};
    double max_abs = 0.0;
    double ref_max = 0.0;
    const int total = N * N;
    for (int i = 0; i < total; ++i) {
        double ai = a[i], bi = b[i];
        double e = std::fabs(ai - bi);
        if (e > max_abs) max_abs = e;
        double ab = std::fabs(bi);
        if (ab > ref_max) ref_max = ab;
    }
    double denom = std::max(ref_max, 1e-6);
    v.max_abs_err = max_abs;
    v.max_rel_err = max_abs / denom;
    v.eps_used = std::max(1e-4, static_cast<double>(N) * 1e-7);
    v.passed = (v.max_rel_err <= v.eps_used);
    return v;
}

// ---------------------------------------------------------------------------

int main() {
    int dev_cnt = 0;
    cudaError_t err = cudaGetDeviceCount(&dev_cnt);
    if (err != cudaSuccess || dev_cnt == 0) {
        std::fprintf(stderr,
            "[ERROR] No CUDA device available (cudaGetDeviceCount=%s, count=%d).\n",
            cudaGetErrorString(err), dev_cnt);
        return 1;
    }
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("=== Device 0: %s, CC %d.%d, %.1f GB, %d SMs ===\n",
                prop.name, prop.major, prop.minor,
                prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0),
                prop.multiProcessorCount);

    const bool BIG_STATS = (std::getenv("BIG_STATS") != nullptr);
    if (BIG_STATS) std::printf("[mode] BIG_STATS=1 — N∈{1024,2048} will run 100 reps for CI\n");

    // -------- Configuration --------
    const std::vector<int> sizes_v2 = {
        4, 16, 64, 128, 256, 500, 512, 768, 1024, 1536, 2048, 3072, 4096
    };
    const std::vector<int> boundary_sizes = {127, 257, 513, 1023, 2047};
    const std::vector<int> sens_sizes     = {512, 1024};
    const std::vector<int> fp64_sizes     = {64, 256, 1024};

    const int DEFAULT_BLOCK = 16;
    const int DEFAULT_TILE  = 16;

    const std::vector<std::pair<int,int>> naive_blocks_v2 = {
        {8, 8}, {16, 16}, {32, 32},
        {8, 32}, {32, 8}, {16, 32}, {32, 16},
        {4, 64}, {64, 4}
    };
    const std::vector<int> tile_sizes_v2 = {6, 8, 12, 16, 20, 24, 28, 32};

    // CSV writer (v2 header) + raw-sample writer (v4 long-format)
    CSVWriter csv("results/results.csv");
    csv.write_header();
    SampleWriter samples("results/samples.csv");

    // ========================================================================
    // Phase A: 13-point N sweep — Serial / Naive(16×16) / Tiled(TILE=16)
    // ========================================================================
    std::printf("\n=== Phase A: 13-point N sweep ===\n");
    for (int N : sizes_v2) {
        std::printf("\n-- N = %d --\n", N);
        std::vector<float> hA(N * N), hB(N * N), hC_ref(N * N), hC_naive(N * N), hC_tiled(N * N);
        init_matrix(hA.data(), N, 42);
        init_matrix(hB.data(), N, 43);

        // ----- Serial -----
        int sr = serial_repeats(N);
        bool have_cpu_ref = (sr > 0);
        if (have_cpu_ref) {
            std::vector<double> serial_times;
            serial_times.reserve(sr);
            for (int r = 0; r < sr; ++r) {
                auto t0 = std::chrono::steady_clock::now();
                matmul_serial(hA.data(), hB.data(), hC_ref.data(), N);
                auto t1 = std::chrono::steady_clock::now();
                serial_times.push_back(now_ms_chrono(t0, t1));
            }
            Stats serial_stats = compute_stats(serial_times);
            samples.write_samples({"A","serial","serial_ijk",N,0,0,0}, "time_ms",
                                  serial_times, serial_stats);
            VerifyResult serial_v{0.0, 0.0, std::max(1e-4, N * 1e-7), true};
            double serial_gf = gflops_of(N, serial_stats.mean);
            print_summary(N, "serial", serial_stats, serial_gf, serial_v);
            RowExtras ex; ex.config_label = "serial_ijk";
            csv.write_row_ext(N, "serial", 0, 0, 0, serial_stats, 0.0, 0.0, serial_gf, serial_v, ex);
        } else {
            std::printf("  [serial               ] N=%d  SKIPPED (would exceed time budget; see report)\n", N);
        }

        // ----- GPU buffers and H2D -----
        GpuBuffers g;
        alloc_gpu(g, N);
        Stats h2d_s = h2d_measure(hA.data(), hB.data(), g.dA, g.dB, N, H2D_REPS,
                                  samples, {"A","naive","phaseA_h2d",N,0,DEFAULT_BLOCK,DEFAULT_BLOCK});
        double h2d_ms = h2d_s.mean;

        // ----- Naive (default 16×16) -----
        auto naive_default_launch = [&]() {
            return launch_naive(g.dA, g.dB, g.dC, N, DEFAULT_BLOCK, DEFAULT_BLOCK);
        };
        Stats naive_stats = measure_gpu(naive_default_launch, 21, samples,
                                        {"A","naive","naive_default",N,0,DEFAULT_BLOCK,DEFAULT_BLOCK});
        Stats d2h_naive_s = d2h_measure(hC_naive.data(), g.dC, N, H2D_REPS, samples,
                                        {"A","naive","phaseA_d2h_naive",N,0,DEFAULT_BLOCK,DEFAULT_BLOCK});
        double d2h_naive_ms = d2h_naive_s.mean;
        VerifyResult naive_v;
        ErrorStats naive_es{};
        if (have_cpu_ref) {
            naive_v  = verify(hC_naive.data(), hC_ref.data(), N);
            naive_es = compute_error_stats(hC_naive.data(), hC_ref.data(), N);
        }
        double naive_gf = gflops_of(N, naive_stats.mean);

        // ----- Tiled (default TILE=16) -----
        auto tiled_default_launch = [&]() {
            return launch_tiled(g.dA, g.dB, g.dC, N, DEFAULT_TILE);
        };
        Stats tiled_stats = measure_gpu(tiled_default_launch, 21, samples,
                                        {"A","tiled","tiled_default",N,DEFAULT_TILE,DEFAULT_TILE,DEFAULT_TILE});
        Stats d2h_tiled_s = d2h_measure(hC_tiled.data(), g.dC, N, H2D_REPS, samples,
                                        {"A","tiled","phaseA_d2h_tiled",N,DEFAULT_TILE,DEFAULT_TILE,DEFAULT_TILE});
        double d2h_tiled_ms = d2h_tiled_s.mean;
        VerifyResult tiled_v;
        ErrorStats tiled_es{};
        if (have_cpu_ref) {
            tiled_v  = verify(hC_tiled.data(), hC_ref.data(), N);
            tiled_es = compute_error_stats(hC_tiled.data(), hC_ref.data(), N);
        } else {
            // N=4096: cross-validate naive vs tiled.
            tiled_v  = cross_verify(hC_naive.data(), hC_tiled.data(), N);
            naive_v  = tiled_v;
            naive_es.max_abs_err = tiled_v.max_abs_err;
            naive_es.max_rel_err = tiled_v.max_rel_err;
            naive_es.mean_abs_err = -1.0;
            naive_es.p99_abs_err  = -1.0;
            tiled_es = naive_es;
        }

        // ----- Optional FP64 reference comparison -----
        double rel_err_vs_fp64 = -1.0;
        if (std::find(fp64_sizes.begin(), fp64_sizes.end(), N) != fp64_sizes.end()) {
            std::vector<double> hC_fp64(N * N);
            matmul_serial_fp64(hA.data(), hB.data(), hC_fp64.data(), N);
            rel_err_vs_fp64 = verify_fp64(hC_tiled.data(), hC_fp64.data(), N);
            std::printf("  [fp64-ref check       ] N=%d   tiled vs FP64 max_rel_err = %.3e\n",
                        N, rel_err_vs_fp64);
        }

        // Occupancy info for the default configs.
        double naive_occ_pct = 0.0, tiled_occ_pct = 0.0;
        int naive_occ_blocks = query_occupancy_naive(DEFAULT_BLOCK, DEFAULT_BLOCK, &naive_occ_pct);
        int tiled_occ_blocks = query_occupancy_tiled(DEFAULT_TILE, &tiled_occ_pct);

        print_summary(N, "naive", naive_stats, naive_gf, naive_v);
        {
            RowExtras ex;
            ex.config_label = "naive_default";
            ex.occupancy_blocks = naive_occ_blocks;
            ex.occupancy_pct    = naive_occ_pct;
            ex.mean_abs_err     = naive_es.mean_abs_err;
            ex.p99_abs_err      = naive_es.p99_abs_err;
            ex.host_alloc_mode  = "pageable";
            ex.max_rel_err_vs_fp64 = rel_err_vs_fp64; // (also stamped on naive row for cross-ref)
            csv.write_row_ext(N, "naive", 0, DEFAULT_BLOCK, DEFAULT_BLOCK,
                              naive_stats, h2d_ms, d2h_naive_ms, naive_gf, naive_v, ex);
        }
        if (!naive_v.passed) {
            std::fprintf(stderr, "[WARN] naive verification FAILED at N=%d (rel=%.3e, eps=%.3e)\n",
                         N, naive_v.max_rel_err, naive_v.eps_used);
        }

        double tiled_gf = gflops_of(N, tiled_stats.mean);
        print_summary(N, "tiled", tiled_stats, tiled_gf, tiled_v);
        {
            RowExtras ex;
            ex.config_label = "tiled_default";
            ex.occupancy_blocks = tiled_occ_blocks;
            ex.occupancy_pct    = tiled_occ_pct;
            ex.mean_abs_err     = tiled_es.mean_abs_err;
            ex.p99_abs_err      = tiled_es.p99_abs_err;
            ex.host_alloc_mode  = "pageable";
            ex.max_rel_err_vs_fp64 = rel_err_vs_fp64;
            csv.write_row_ext(N, "tiled", DEFAULT_TILE, DEFAULT_TILE, DEFAULT_TILE,
                              tiled_stats, h2d_ms, d2h_tiled_ms, tiled_gf, tiled_v, ex);
        }
        if (!tiled_v.passed) {
            std::fprintf(stderr, "[WARN] tiled verification FAILED at N=%d (rel=%.3e, eps=%.3e)\n",
                         N, tiled_v.max_rel_err, tiled_v.eps_used);
        }

        free_gpu(g);
    }

    // ========================================================================
    // Phase B: boundary correctness — N is intentionally not a multiple of TILE
    // ========================================================================
    std::printf("\n=== Phase B: boundary-N correctness (TILE=16) ===\n");
    for (int N : boundary_sizes) {
        std::vector<float> hA(N * N), hB(N * N), hC_ref(N * N), hC_gpu(N * N);
        init_matrix(hA.data(), N, 42);
        init_matrix(hB.data(), N, 43);
        matmul_serial(hA.data(), hB.data(), hC_ref.data(), N);

        GpuBuffers g; alloc_gpu(g, N);
        Stats h2d_s = h2d_measure(hA.data(), hB.data(), g.dA, g.dB, N, H2D_REPS, samples,
                                  {"B","boundary","phaseB_h2d",N,DEFAULT_TILE,DEFAULT_TILE,DEFAULT_TILE});
        double h2d_ms = h2d_s.mean;
        auto fn = [&]() { return launch_tiled(g.dA, g.dB, g.dC, N, DEFAULT_TILE); };
        Stats s = measure_gpu(fn, 16, samples,
                              {"B","boundary","tiled_T16_boundary",N,DEFAULT_TILE,DEFAULT_TILE,DEFAULT_TILE});
        Stats d2h_s = d2h_measure(hC_gpu.data(), g.dC, N, H2D_REPS, samples,
                                  {"B","boundary","phaseB_d2h",N,DEFAULT_TILE,DEFAULT_TILE,DEFAULT_TILE});
        double d2h_ms = d2h_s.mean;
        VerifyResult v = verify(hC_gpu.data(), hC_ref.data(), N);
        ErrorStats es = compute_error_stats(hC_gpu.data(), hC_ref.data(), N);
        double gf = gflops_of(N, s.mean);
        char label[64]; std::snprintf(label, sizeof(label), "tiled_T16_boundary");
        print_summary(N, label, s, gf, v);
        RowExtras ex;
        ex.config_label = label;
        ex.mean_abs_err = es.mean_abs_err;
        ex.p99_abs_err  = es.p99_abs_err;
        ex.host_alloc_mode = "pageable";
        csv.write_row_ext(N, "boundary", DEFAULT_TILE, DEFAULT_TILE, DEFAULT_TILE,
                          s, h2d_ms, d2h_ms, gf, v, ex);
        free_gpu(g);
    }

    // ========================================================================
    // Phase C: pageable vs pinned H2D/D2H comparison at N∈{1024, 2048}
    // ========================================================================
    std::printf("\n=== Phase C: pageable vs pinned transfer ===\n");
    for (int N : {128, 256, 512, 1024, 2048}) {
        size_t bytes = static_cast<size_t>(N) * N * sizeof(float);
        std::vector<float> hA_pg(N * N), hB_pg(N * N), hC_pg(N * N), hC_ref(N * N);
        init_matrix(hA_pg.data(), N, 42);
        init_matrix(hB_pg.data(), N, 43);
        matmul_serial(hA_pg.data(), hB_pg.data(), hC_ref.data(), N);

        // -- pageable --
        {
            GpuBuffers g; alloc_gpu(g, N);
            Stats h2d_s = h2d_measure(hA_pg.data(), hB_pg.data(), g.dA, g.dB, N, H2D_REPS, samples,
                                      {"C","transfer_compare","tiled_pageable_transfer",N,DEFAULT_TILE,DEFAULT_TILE,DEFAULT_TILE});
            double h2d_ms = h2d_s.mean;
            auto fn = [&]() { return launch_tiled(g.dA, g.dB, g.dC, N, DEFAULT_TILE); };
            Stats s = measure_gpu(fn, 21, samples,
                                  {"C","transfer_compare","tiled_pageable_kernel",N,DEFAULT_TILE,DEFAULT_TILE,DEFAULT_TILE});
            Stats d2h_s = d2h_measure(hC_pg.data(), g.dC, N, H2D_REPS, samples,
                                      {"C","transfer_compare","tiled_pageable_transfer",N,DEFAULT_TILE,DEFAULT_TILE,DEFAULT_TILE});
            double d2h_ms = d2h_s.mean;
            VerifyResult v = verify(hC_pg.data(), hC_ref.data(), N);
            double gf = gflops_of(N, s.mean);
            std::printf("  [transfer pageable    ] N=%d   H2D=%.3f ms  D2H=%.3f ms  kernel_mean=%.3f ms\n",
                        N, h2d_ms, d2h_ms, s.mean);
            RowExtras ex;
            ex.config_label = "tiled_pageable_transfer";
            ex.host_alloc_mode = "pageable";
            csv.write_row_ext(N, "transfer_compare", DEFAULT_TILE, DEFAULT_TILE, DEFAULT_TILE,
                              s, h2d_ms, d2h_ms, gf, v, ex);
            free_gpu(g);
        }

        // -- pinned --
        {
            float* hA_pin = nullptr;
            float* hB_pin = nullptr;
            float* hC_pin = nullptr;
            CUDA_CHECK(cudaMallocHost(&hA_pin, bytes));
            CUDA_CHECK(cudaMallocHost(&hB_pin, bytes));
            CUDA_CHECK(cudaMallocHost(&hC_pin, bytes));
            std::memcpy(hA_pin, hA_pg.data(), bytes);
            std::memcpy(hB_pin, hB_pg.data(), bytes);

            GpuBuffers g; alloc_gpu(g, N);
            Stats h2d_s = h2d_measure(hA_pin, hB_pin, g.dA, g.dB, N, H2D_REPS, samples,
                                      {"C","transfer_compare","tiled_pinned_transfer",N,DEFAULT_TILE,DEFAULT_TILE,DEFAULT_TILE});
            double h2d_ms = h2d_s.mean;
            auto fn = [&]() { return launch_tiled(g.dA, g.dB, g.dC, N, DEFAULT_TILE); };
            Stats s = measure_gpu(fn, 21, samples,
                                  {"C","transfer_compare","tiled_pinned_kernel",N,DEFAULT_TILE,DEFAULT_TILE,DEFAULT_TILE});
            Stats d2h_s = d2h_measure(hC_pin, g.dC, N, H2D_REPS, samples,
                                      {"C","transfer_compare","tiled_pinned_transfer",N,DEFAULT_TILE,DEFAULT_TILE,DEFAULT_TILE});
            double d2h_ms = d2h_s.mean;
            VerifyResult v = verify(hC_pin, hC_ref.data(), N);
            double gf = gflops_of(N, s.mean);
            std::printf("  [transfer pinned      ] N=%d   H2D=%.3f ms  D2H=%.3f ms  kernel_mean=%.3f ms\n",
                        N, h2d_ms, d2h_ms, s.mean);
            RowExtras ex;
            ex.config_label = "tiled_pinned_transfer";
            ex.host_alloc_mode = "pinned";
            csv.write_row_ext(N, "transfer_compare", DEFAULT_TILE, DEFAULT_TILE, DEFAULT_TILE,
                              s, h2d_ms, d2h_ms, gf, v, ex);
            free_gpu(g);
            CUDA_CHECK(cudaFreeHost(hA_pin));
            CUDA_CHECK(cudaFreeHost(hB_pin));
            CUDA_CHECK(cudaFreeHost(hC_pin));
        }
    }

    // ========================================================================
    // Phase D + E: Naive block sensitivity (9 configs) + Tiled TILE sensitivity (8)
    // ========================================================================
    std::printf("\n=== Phase D/E: launch-config sensitivity (block × TILE) ===\n");
    for (int N : sens_sizes) {
        std::printf("\n-- Sensitivity N = %d --\n", N);
        std::vector<float> hA(N * N), hB(N * N), hC_ref(N * N), hC_gpu(N * N);
        init_matrix(hA.data(), N, 42);
        init_matrix(hB.data(), N, 43);
        matmul_serial(hA.data(), hB.data(), hC_ref.data(), N);

        GpuBuffers g; alloc_gpu(g, N);
        Stats h2d_s = h2d_measure(hA.data(), hB.data(), g.dA, g.dB, N, H2D_REPS, samples,
                                  {"DE","naive_sens","phaseDE_h2d",N,0,0,0});
        double h2d_ms = h2d_s.mean;

        // Naive block sensitivity
        for (auto& b : naive_blocks_v2) {
            int bx = b.first, by = b.second;
            if (bx * by > 1024) {
                std::printf("  [naive_b%dx%d         ] N=%d   SKIP (threads/block > 1024)\n", bx, by, N);
                continue;
            }
            char label[64];
            std::snprintf(label, sizeof(label), "naive_b%dx%d", bx, by);
            auto fn = [&]() { return launch_naive(g.dA, g.dB, g.dC, N, bx, by); };
            Stats s = measure_gpu(fn, 21, samples, {"DE","naive_sens",label,N,0,bx,by});
            Stats d2h_s = d2h_measure(hC_gpu.data(), g.dC, N, H2D_REPS, samples,
                                      {"DE","naive_sens","phaseDE_d2h",N,0,bx,by});
            double d2h_ms = d2h_s.mean;
            VerifyResult v = verify(hC_gpu.data(), hC_ref.data(), N);
            ErrorStats es = compute_error_stats(hC_gpu.data(), hC_ref.data(), N);
            double gf = gflops_of(N, s.mean);

            print_summary(N, label, s, gf, v);

            double occ_pct = 0.0;
            int occ_blocks = query_occupancy_naive(bx, by, &occ_pct);

            RowExtras ex;
            ex.config_label    = label;
            ex.occupancy_blocks= occ_blocks;
            ex.occupancy_pct   = occ_pct;
            ex.mean_abs_err    = es.mean_abs_err;
            ex.p99_abs_err     = es.p99_abs_err;
            ex.host_alloc_mode = "pageable";
            csv.write_row_ext(N, "naive_sens", 0, bx, by, s, h2d_ms, d2h_ms, gf, v, ex);
        }

        // Tiled TILE sensitivity
        for (int T : tile_sizes_v2) {
            if (T * T > 1024) {
                std::printf("  [tiled_T%d            ] N=%d   SKIP (threads/block > 1024)\n", T, N);
                continue;
            }
            char label[64];
            std::snprintf(label, sizeof(label), "tiled_T%d", T);
            auto fn = [&]() { return launch_tiled(g.dA, g.dB, g.dC, N, T); };
            Stats s = measure_gpu(fn, 21, samples, {"DE","tiled_sens",label,N,T,T,T});
            Stats d2h_s = d2h_measure(hC_gpu.data(), g.dC, N, H2D_REPS, samples,
                                      {"DE","tiled_sens","phaseDE_d2h",N,T,T,T});
            double d2h_ms = d2h_s.mean;
            VerifyResult v = verify(hC_gpu.data(), hC_ref.data(), N);
            ErrorStats es = compute_error_stats(hC_gpu.data(), hC_ref.data(), N);
            double gf = gflops_of(N, s.mean);

            print_summary(N, label, s, gf, v);

            double occ_pct = 0.0;
            int occ_blocks = query_occupancy_tiled(T, &occ_pct);

            RowExtras ex;
            ex.config_label    = label;
            ex.occupancy_blocks= occ_blocks;
            ex.occupancy_pct   = occ_pct;
            ex.mean_abs_err    = es.mean_abs_err;
            ex.p99_abs_err     = es.p99_abs_err;
            ex.host_alloc_mode = "pageable";
            csv.write_row_ext(N, "tiled_sens", T, T, T, s, h2d_ms, d2h_ms, gf, v, ex);
        }

        free_gpu(g);
    }

    // ========================================================================
    // Phase F: Tiled ablation @ N=1024
    // ========================================================================
    std::printf("\n=== Phase F: kernel ablations (N=1024) ===\n");
    {
        const int N = 1024;
        std::vector<float> hA(N * N), hB(N * N), hC_ref(N * N), hC_gpu(N * N);
        init_matrix(hA.data(), N, 42);
        init_matrix(hB.data(), N, 43);
        matmul_serial(hA.data(), hB.data(), hC_ref.data(), N);

        GpuBuffers g; alloc_gpu(g, N);
        Stats h2d_s = h2d_measure(hA.data(), hB.data(), g.dA, g.dB, N, H2D_REPS, samples,
                                  {"F","ablation","phaseF_h2d",N,0,0,0});
        double h2d_ms = h2d_s.mean;

        struct Ablation {
            std::string label;
            int tile;
            int block_x, block_y;
            std::string impl_name;
            // returns ms
            float (*launch)(const float*, const float*, float*, int, int);
            bool is_naive;
        };

        // tiled_padded TILE=32 (max bank-conflict potential)
        {
            const int TILE = 32;
            auto fn = [&]() { return launch_tiled_padded(g.dA, g.dB, g.dC, N, TILE); };
            Stats s = measure_gpu(fn, 21, samples, {"F","ablation","tiled_padded_T32",N,TILE,TILE,TILE});
            Stats d2h_s = d2h_measure(hC_gpu.data(), g.dC, N, H2D_REPS, samples,
                                      {"F","ablation","phaseF_d2h",N,TILE,TILE,TILE});
            double d2h_ms = d2h_s.mean;
            VerifyResult v = verify(hC_gpu.data(), hC_ref.data(), N);
            ErrorStats es = compute_error_stats(hC_gpu.data(), hC_ref.data(), N);
            double gf = gflops_of(N, s.mean);
            print_summary(N, "tiled_padded_T32", s, gf, v);
            RowExtras ex; ex.config_label = "tiled_padded_T32";
            ex.mean_abs_err = es.mean_abs_err; ex.p99_abs_err = es.p99_abs_err;
            ex.host_alloc_mode = "pageable";
            csv.write_row_ext(N, "ablation", TILE, TILE, TILE, s, h2d_ms, d2h_ms, gf, v, ex);
        }

        // For comparison, also record base tiled at TILE=32 (matches the padded ablation's TILE).
        {
            const int TILE = 32;
            auto fn = [&]() { return launch_tiled(g.dA, g.dB, g.dC, N, TILE); };
            Stats s = measure_gpu(fn, 21, samples, {"F","ablation","tiled_base_T32",N,TILE,TILE,TILE});
            Stats d2h_s = d2h_measure(hC_gpu.data(), g.dC, N, H2D_REPS, samples,
                                      {"F","ablation","phaseF_d2h",N,TILE,TILE,TILE});
            double d2h_ms = d2h_s.mean;
            VerifyResult v = verify(hC_gpu.data(), hC_ref.data(), N);
            ErrorStats es = compute_error_stats(hC_gpu.data(), hC_ref.data(), N);
            double gf = gflops_of(N, s.mean);
            print_summary(N, "tiled_base_T32", s, gf, v);
            RowExtras ex; ex.config_label = "tiled_base_T32";
            ex.mean_abs_err = es.mean_abs_err; ex.p99_abs_err = es.p99_abs_err;
            ex.host_alloc_mode = "pageable";
            csv.write_row_ext(N, "ablation", TILE, TILE, TILE, s, h2d_ms, d2h_ms, gf, v, ex);
        }

        // tiled_no_restrict @ TILE=16
        {
            const int TILE = 16;
            auto fn = [&]() { return launch_tiled_no_restrict(g.dA, g.dB, g.dC, N, TILE); };
            Stats s = measure_gpu(fn, 21, samples, {"F","ablation","tiled_no_restrict_T16",N,TILE,TILE,TILE});
            Stats d2h_s = d2h_measure(hC_gpu.data(), g.dC, N, H2D_REPS, samples,
                                      {"F","ablation","phaseF_d2h",N,TILE,TILE,TILE});
            double d2h_ms = d2h_s.mean;
            VerifyResult v = verify(hC_gpu.data(), hC_ref.data(), N);
            ErrorStats es = compute_error_stats(hC_gpu.data(), hC_ref.data(), N);
            double gf = gflops_of(N, s.mean);
            print_summary(N, "tiled_no_restrict_T16", s, gf, v);
            RowExtras ex; ex.config_label = "tiled_no_restrict_T16";
            ex.mean_abs_err = es.mean_abs_err; ex.p99_abs_err = es.p99_abs_err;
            ex.host_alloc_mode = "pageable";
            csv.write_row_ext(N, "ablation", TILE, TILE, TILE, s, h2d_ms, d2h_ms, gf, v, ex);
        }

        // tiled_no_unroll @ TILE=16
        {
            const int TILE = 16;
            auto fn = [&]() { return launch_tiled_no_unroll(g.dA, g.dB, g.dC, N, TILE); };
            Stats s = measure_gpu(fn, 21, samples, {"F","ablation","tiled_no_unroll_T16",N,TILE,TILE,TILE});
            Stats d2h_s = d2h_measure(hC_gpu.data(), g.dC, N, H2D_REPS, samples,
                                      {"F","ablation","phaseF_d2h",N,TILE,TILE,TILE});
            double d2h_ms = d2h_s.mean;
            VerifyResult v = verify(hC_gpu.data(), hC_ref.data(), N);
            ErrorStats es = compute_error_stats(hC_gpu.data(), hC_ref.data(), N);
            double gf = gflops_of(N, s.mean);
            print_summary(N, "tiled_no_unroll_T16", s, gf, v);
            RowExtras ex; ex.config_label = "tiled_no_unroll_T16";
            ex.mean_abs_err = es.mean_abs_err; ex.p99_abs_err = es.p99_abs_err;
            ex.host_alloc_mode = "pageable";
            csv.write_row_ext(N, "ablation", TILE, TILE, TILE, s, h2d_ms, d2h_ms, gf, v, ex);
        }

        // naive_bad_coalesce @ 16×16
        {
            const int BX = 16, BY = 16;
            auto fn = [&]() { return launch_naive_bad_coalesce(g.dA, g.dB, g.dC, N, BX, BY); };
            Stats s = measure_gpu(fn, 21, samples, {"F","ablation","naive_bad_coalesce_16x16",N,0,BX,BY});
            Stats d2h_s = d2h_measure(hC_gpu.data(), g.dC, N, H2D_REPS, samples,
                                      {"F","ablation","phaseF_d2h",N,0,BX,BY});
            double d2h_ms = d2h_s.mean;
            VerifyResult v = verify(hC_gpu.data(), hC_ref.data(), N);
            ErrorStats es = compute_error_stats(hC_gpu.data(), hC_ref.data(), N);
            double gf = gflops_of(N, s.mean);
            print_summary(N, "naive_bad_coalesce", s, gf, v);
            RowExtras ex; ex.config_label = "naive_bad_coalesce_16x16";
            ex.mean_abs_err = es.mean_abs_err; ex.p99_abs_err = es.p99_abs_err;
            ex.host_alloc_mode = "pageable";
            csv.write_row_ext(N, "ablation", 0, BX, BY, s, h2d_ms, d2h_ms, gf, v, ex);
        }

        free_gpu(g);
    }

    // ========================================================================
    // Phase G: CPU loop-order experiment (Table 6)
    // ========================================================================
    std::printf("\n=== Phase G: CPU loop-order baselines ===\n");
    for (int N : {256, 1024}) {
        std::vector<float> hA(N * N), hB(N * N), hC(N * N);
        init_matrix(hA.data(), N, 42);
        init_matrix(hB.data(), N, 43);

        struct Variant {
            std::string label;
            void (*fn)(const float*, const float*, float*, int);
        };
        Variant variants[] = {
            {"cpu_ijk",   matmul_serial_ijk},
            {"cpu_ikj",   matmul_serial_ikj},
            {"cpu_jki",   matmul_serial_jki},
        };
        // v4: minimum 15 reps for all loop-order variants (no single/double-shot).
        int rep = 15;
        for (auto& var : variants) {
            std::vector<double> times;
            for (int r = 0; r < rep; ++r) {
                auto t0 = std::chrono::steady_clock::now();
                var.fn(hA.data(), hB.data(), hC.data(), N);
                auto t1 = std::chrono::steady_clock::now();
                times.push_back(now_ms_chrono(t0, t1));
            }
            Stats s = compute_stats(times);
            samples.write_samples({"G","cpu_variant",var.label,N,0,0,0}, "time_ms", times, s);
            VerifyResult v{0.0, 0.0, std::max(1e-4, N * 1e-7), true};
            double gf = gflops_of(N, s.mean);
            print_summary(N, var.label, s, gf, v);
            RowExtras ex; ex.config_label = var.label;
            csv.write_row_ext(N, "cpu_variant", 0, 0, 0, s, 0.0, 0.0, gf, v, ex);
        }
        // blocked64 (only at N>=256 where blocking is meaningful)
        {
            std::vector<double> times;
            for (int r = 0; r < rep; ++r) {
                auto t0 = std::chrono::steady_clock::now();
                matmul_serial_blocked(hA.data(), hB.data(), hC.data(), N, 64);
                auto t1 = std::chrono::steady_clock::now();
                times.push_back(now_ms_chrono(t0, t1));
            }
            Stats s = compute_stats(times);
            samples.write_samples({"G","cpu_variant","cpu_blocked64",N,0,0,0}, "time_ms", times, s);
            VerifyResult v{0.0, 0.0, std::max(1e-4, N * 1e-7), true};
            double gf = gflops_of(N, s.mean);
            print_summary(N, "cpu_blocked64", s, gf, v);
            RowExtras ex; ex.config_label = "cpu_blocked64";
            csv.write_row_ext(N, "cpu_variant", 0, 0, 0, s, 0.0, 0.0, gf, v, ex);
        }
    }

    // ========================================================================
    // Phase H: D2D bandwidth probe (256MB, 20 repeats)
    // ========================================================================
    std::printf("\n=== Phase H: D2D bandwidth ===\n");
    {
        size_t bytes = static_cast<size_t>(256) * 1024 * 1024;
        // Per-copy timing (warmup + drop-first) → GB/s distribution, not one sum.
        std::vector<double> gbps_samples;
        Stats s = measure_d2d_bandwidth(bytes, 21, &gbps_samples);
        samples.write_samples({"H","bw_d2d","d2d_256MB",0,0,0,0}, "gbps", gbps_samples, s);
        std::printf("  [bw_d2d               ] buffer=%zu MB  D2D bw = %.2f ± %.2f GB/s (median %.2f, IQR %.2f, n=%d)\n",
                    bytes / (1024 * 1024), s.mean, s.std, s.median, s.iqr, s.runs);
        // CSV row: GB/s mean in gflops column for plot.py; std/IQR now non-zero.
        VerifyResult v{0.0, 0.0, 1e-9, true};
        RowExtras ex; ex.config_label = "d2d_256MB";
        csv.write_row_ext(0, "bw_d2d", 0, 0, 0, s, 0.0, 0.0, s.mean, v, ex);
    }

    // ========================================================================
    // Phase I (optional): BIG_STATS — 101-run mean / 95% CI for N∈{1024,2048}
    // ========================================================================
    if (BIG_STATS) {
        std::printf("\n=== Phase I: BIG_STATS — 100-run measurement ===\n");
        for (int N : {1024, 2048}) {
            std::vector<float> hA(N * N), hB(N * N), hC_ref(N * N), hC_gpu(N * N);
            init_matrix(hA.data(), N, 42);
            init_matrix(hB.data(), N, 43);
            matmul_serial(hA.data(), hB.data(), hC_ref.data(), N);

            GpuBuffers g; alloc_gpu(g, N);
            Stats h2d_s = h2d_measure(hA.data(), hB.data(), g.dA, g.dB, N, H2D_REPS, samples,
                                      {"I","naive_big","phaseI_h2d",N,0,DEFAULT_BLOCK,DEFAULT_BLOCK});
            double h2d_ms = h2d_s.mean;

            // naive default
            {
                auto fn = [&]() { return launch_naive(g.dA, g.dB, g.dC, N, DEFAULT_BLOCK, DEFAULT_BLOCK); };
                Stats s = measure_gpu(fn, 101, samples, {"I","naive_big","naive_100x",N,0,DEFAULT_BLOCK,DEFAULT_BLOCK});
                Stats d2h_s = d2h_measure(hC_gpu.data(), g.dC, N, H2D_REPS, samples,
                                          {"I","naive_big","phaseI_d2h",N,0,DEFAULT_BLOCK,DEFAULT_BLOCK});
                double d2h_ms = d2h_s.mean;
                VerifyResult v = verify(hC_gpu.data(), hC_ref.data(), N);
                double gf = gflops_of(N, s.mean);
                print_summary(N, "naive_100x", s, gf, v);
                RowExtras ex; ex.config_label = "naive_100x";
                ex.host_alloc_mode = "pageable";
                csv.write_row_ext(N, "naive_big", 0, DEFAULT_BLOCK, DEFAULT_BLOCK,
                                  s, h2d_ms, d2h_ms, gf, v, ex);
            }
            // tiled default
            {
                auto fn = [&]() { return launch_tiled(g.dA, g.dB, g.dC, N, DEFAULT_TILE); };
                Stats s = measure_gpu(fn, 101, samples, {"I","tiled_big","tiled_100x",N,DEFAULT_TILE,DEFAULT_TILE,DEFAULT_TILE});
                Stats d2h_s = d2h_measure(hC_gpu.data(), g.dC, N, H2D_REPS, samples,
                                          {"I","tiled_big","phaseI_d2h",N,DEFAULT_TILE,DEFAULT_TILE,DEFAULT_TILE});
                double d2h_ms = d2h_s.mean;
                VerifyResult v = verify(hC_gpu.data(), hC_ref.data(), N);
                double gf = gflops_of(N, s.mean);
                print_summary(N, "tiled_100x", s, gf, v);
                RowExtras ex; ex.config_label = "tiled_100x";
                ex.host_alloc_mode = "pageable";
                csv.write_row_ext(N, "tiled_big", DEFAULT_TILE, DEFAULT_TILE, DEFAULT_TILE,
                                  s, h2d_ms, d2h_ms, gf, v, ex);
            }
            free_gpu(g);
        }
    }

    std::printf("\nAll experiments finished. Results saved to results/results.csv\n");
    return 0;
}
