// Out-of-scope micro-architecture exploration driver (Phases J–M).
//
// Writes results/results_microarch.csv (same schema as results.csv, via the
// shared CSVWriter). Reuses utils.cpp (init/verify/stats/CSV), matmul_cpu.cpp
// (serial_fp64 reference) and matmul_gpu.cu (baseline launch_tiled / run_warmup)
// by linking them in; main.cu is intentionally excluded (no main() clash).
//
//   Phase J — FP32 register tiling + double buffering (pure FP32, float-compliant)
//   Phase K — Tensor Core TF32 / FP16 (intentionally beyond the 'float' requirement)
//   Phase L — cuBLAS FP32 / TF32 / FP16 ceiling
//   Phase M — async stream overlap (end-to-end wall time)
//
// TF32/FP16 deliberately exceed the strict eps(N); a relaxed tolerance gates the
// `passed` flag, while max_rel_err_vs_fp64 is always recorded for the
// accuracy/performance trade-off analysis.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#include <cuda_runtime.h>
#include <cublas_v2.h>

#include "matmul_cpu.h"
#include "matmul_gpu.cuh"
#include "matmul_advanced.cuh"
#include "utils.h"

// ---------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------

static double gflops_of(int N, double ms) {
    if (ms <= 0.0) return 0.0;
    return 2.0 * static_cast<double>(N) * N * N / (ms * 1.0e6);
}

static std::vector<double> drop_first(const std::vector<double>& v) {
    if (v.size() <= 1) return v;
    return std::vector<double>(v.begin() + 1, v.end());
}

template <typename LaunchFn>
static Stats measure_gpu(LaunchFn launch, int total_runs_with_drop,
                         SampleWriter& sw, const SampleKey& key) {
    run_warmup();
    std::vector<double> times;
    times.reserve(total_runs_with_drop);
    for (int i = 0; i < total_runs_with_drop; ++i)
        times.push_back(static_cast<double>(launch()));
    std::vector<double> kept = drop_first(times);
    Stats s = compute_stats(kept);
    sw.write_samples(key, "time_ms", kept, s);
    return s;
}

struct AccErr { double max_abs = 0, max_rel = 0, mean_abs = 0, p99_abs = 0; };

// Error of a GPU FP32 result against an FP64 reference.
static AccErr acc_vs_fp64(const float* C, const double* R, int N) {
    AccErr e;
    const int total = N * N;
    std::vector<double> errs; errs.reserve(total);
    double sum = 0, ref_max = 0;
    for (int i = 0; i < total; ++i) {
        double d = std::fabs(static_cast<double>(C[i]) - R[i]);
        errs.push_back(d);
        sum += d;
        if (d > e.max_abs) e.max_abs = d;
        double ab = std::fabs(R[i]);
        if (ab > ref_max) ref_max = ab;
    }
    e.mean_abs = sum / total;
    e.max_rel = e.max_abs / std::max(ref_max, 1e-6);
    std::sort(errs.begin(), errs.end());
    e.p99_abs = errs[static_cast<size_t>(0.99 * (errs.size() - 1))];
    return e;
}

// Error against an FP32 baseline (used at N=4096 where no FP64 ref is computed).
static AccErr acc_vs_fp32(const float* C, const float* R, int N) {
    ErrorStats es = compute_error_stats(C, R, N);
    AccErr e;
    e.max_abs = es.max_abs_err; e.max_rel = es.max_rel_err;
    e.mean_abs = es.mean_abs_err; e.p99_abs = es.p99_abs_err;
    return e;
}

static void print_row(int N, const std::string& label, const Stats& s,
                      double gf, const AccErr& e, double tol, bool passed,
                      const char* note) {
    std::printf("  [%-20s] N=%-5d mean=%9.4f ms  GFLOPS=%9.2f  rel_err=%.3e (tol %.1e) %s %s\n",
                label.c_str(), N, s.mean, gf, e.max_rel, tol,
                passed ? "PASS" : "FAIL", note ? note : "");
}

// Single point of CSV emission with the relaxed-tol pass flag.
static void record(CSVWriter& csv, int N, const char* impl, const std::string& label,
                   int tile, int bx, int by, const Stats& s, double gf, const AccErr& e,
                   double tol, int occ_blocks, double occ_pct,
                   double h2d_ms, double d2h_ms, const char* host_mode) {
    VerifyResult v{};
    v.max_abs_err = e.max_abs;
    v.max_rel_err = e.max_rel;
    v.eps_used = tol;
    v.passed = (e.max_rel <= tol);
    RowExtras ex;
    ex.config_label = label;
    ex.occupancy_blocks = occ_blocks;
    ex.occupancy_pct = occ_pct;
    ex.mean_abs_err = e.mean_abs;
    ex.p99_abs_err = e.p99_abs;
    ex.max_rel_err_vs_fp64 = e.max_rel;
    if (host_mode) ex.host_alloc_mode = host_mode;
    csv.write_row_ext(N, impl, tile, bx, by, s, h2d_ms, d2h_ms, gf, v, ex);
}

// Per-N cached host data + references.
struct RefData {
    std::vector<float>  hA, hB;
    std::vector<float>  hC_tiled;   // baseline FP32 tiled (FP32 reference)
    std::vector<double> hC_fp64;    // FP64 reference (may be empty)
    bool has_fp64 = false;
};

static double eps_of(int N) { return std::max(1e-4, static_cast<double>(N) * 1e-7); }

// ---------------------------------------------------------------------------

int main() {
    int dev_cnt = 0;
    cudaError_t err = cudaGetDeviceCount(&dev_cnt);
    if (err != cudaSuccess || dev_cnt == 0) {
        std::fprintf(stderr, "[ERROR] No CUDA device (%s, count=%d)\n",
                     cudaGetErrorString(err), dev_cnt);
        return 1;
    }
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("=== Device 0: %s, CC %d.%d, %.1f GB, %d SMs ===\n",
                prop.name, prop.major, prop.minor,
                prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0), prop.multiProcessorCount);
    if (prop.major < 8)
        std::printf("[warn] CC < 8.0: TF32 WMMA and cp.async unavailable; results may be limited.\n");

    const int DEFAULT_TILE = 16;
    const std::vector<int> main_sizes = {1024, 2048, 4096};
    const int BOUNDARY_N = 1000; // not a multiple of 16/32 → padding correctness demo
    const double TF32_TOL = 4e-3;
    const double FP16_TOL = 2e-2;

    CSVWriter csv("results/results_microarch.csv");
    csv.write_header();
    SampleWriter samples("results/samples_microarch.csv");

    // ---- precompute references once (FP64 for N<=2048; baseline tiled for all) ----
    std::printf("\n=== Precomputing references (baseline tiled FP32, FP64 for N<=2048) ===\n");
    std::map<int, RefData> ref;
    std::vector<int> ref_sizes = {BOUNDARY_N, 1024, 2048, 4096};
    for (int N : ref_sizes) {
        RefData rd;
        rd.hA.resize(static_cast<size_t>(N) * N);
        rd.hB.resize(static_cast<size_t>(N) * N);
        rd.hC_tiled.resize(static_cast<size_t>(N) * N);
        init_matrix(rd.hA.data(), N, 42);
        init_matrix(rd.hB.data(), N, 43);

        // baseline tiled FP32 reference
        size_t bytes = static_cast<size_t>(N) * N * sizeof(float);
        float *dA, *dB, *dC;
        CUDA_CHECK(cudaMalloc(&dA, bytes));
        CUDA_CHECK(cudaMalloc(&dB, bytes));
        CUDA_CHECK(cudaMalloc(&dC, bytes));
        CUDA_CHECK(cudaMemcpy(dA, rd.hA.data(), bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dB, rd.hB.data(), bytes, cudaMemcpyHostToDevice));
        launch_tiled(dA, dB, dC, N, DEFAULT_TILE);
        CUDA_CHECK(cudaMemcpy(rd.hC_tiled.data(), dC, bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaFree(dA)); CUDA_CHECK(cudaFree(dB)); CUDA_CHECK(cudaFree(dC));

        if (N <= 2048) {
            rd.hC_fp64.resize(static_cast<size_t>(N) * N);
            matmul_serial_fp64(rd.hA.data(), rd.hB.data(), rd.hC_fp64.data(), N);
            rd.has_fp64 = true;
            std::printf("  [ref N=%-5d] baseline tiled + FP64 reference ready\n", N);
        } else {
            std::printf("  [ref N=%-5d] baseline tiled ready (FP64 skipped; cross-check vs FP32 tiled)\n", N);
        }
        ref.emplace(N, std::move(rd));
    }

    // Accuracy evaluator: FP64 ref when available, else FP32 baseline tiled.
    auto accuracy = [&](int N, const std::vector<float>& C) -> AccErr {
        const RefData& rd = ref.at(N);
        if (rd.has_fp64) return acc_vs_fp64(C.data(), rd.hC_fp64.data(), N);
        return acc_vs_fp32(C.data(), rd.hC_tiled.data(), N);
    };

    // ========================================================================
    // Phase J — FP32 register tiling + double buffering
    // ========================================================================
    std::printf("\n=== Phase J: FP32 register tiling + double buffering ===\n");
    for (int N : main_sizes) {
        std::printf("\n-- N = %d --\n", N);
        const RefData& rd = ref.at(N);
        size_t bytes = static_cast<size_t>(N) * N * sizeof(float);
        float *dA, *dB, *dC;
        CUDA_CHECK(cudaMalloc(&dA, bytes));
        CUDA_CHECK(cudaMalloc(&dB, bytes));
        CUDA_CHECK(cudaMalloc(&dC, bytes));
        CUDA_CHECK(cudaMemcpy(dA, rd.hA.data(), bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dB, rd.hB.data(), bytes, cudaMemcpyHostToDevice));
        std::vector<float> hC(static_cast<size_t>(N) * N);

        struct Variant { const char* label; int config; bool db; };
        std::vector<Variant> variants = {
            {"reg_tiled_64x64_4x4", 0, false},
            {"reg_tiled_128x128_8x8", 1, false},
            {"reg_tiled_db_64x64", 0, true},
        };

        // baseline tiled16 for direct comparison
        {
            auto fn = [&]() { return launch_tiled(dA, dB, dC, N, DEFAULT_TILE); };
            Stats s = measure_gpu(fn, 11, samples,
                                  {"J","reg_baseline","baseline_tiled16",N,DEFAULT_TILE,DEFAULT_TILE,DEFAULT_TILE});
            CUDA_CHECK(cudaMemcpy(hC.data(), dC, bytes, cudaMemcpyDeviceToHost));
            AccErr e = accuracy(N, hC);
            double gf = gflops_of(N, s.mean);
            double occ_pct = 0.0; int occ = query_occupancy_tiled(DEFAULT_TILE, &occ_pct);
            bool pass = (e.max_rel <= eps_of(N));
            print_row(N, "baseline_tiled16", s, gf, e, eps_of(N), pass, "");
            record(csv, N, "reg_baseline", "baseline_tiled16", DEFAULT_TILE, DEFAULT_TILE, DEFAULT_TILE,
                   s, gf, e, eps_of(N), occ, occ_pct, 0.0, 0.0, "pageable");
        }
        for (auto& var : variants) {
            auto fn = [&]() {
                return var.db ? launch_reg_tiled_db(dA, dB, dC, N, var.config)
                              : launch_reg_tiled(dA, dB, dC, N, var.config);
            };
            Stats s = measure_gpu(fn, 11, samples, {"J","reg_tiling",var.label,N,0,0,0});
            CUDA_CHECK(cudaMemcpy(hC.data(), dC, bytes, cudaMemcpyDeviceToHost));
            AccErr e = accuracy(N, hC);
            double gf = gflops_of(N, s.mean);
            double occ_pct = 0.0;
            int occ = query_occupancy_reg_tiled(var.config, var.db ? 1 : 0, &occ_pct);
            bool pass = (e.max_rel <= eps_of(N));
            print_row(N, var.label, s, gf, e, eps_of(N), pass, "");
            if (!pass)
                std::fprintf(stderr, "[WARN] %s FP32 verify FAILED at N=%d (rel=%.3e)\n",
                             var.label, N, e.max_rel);
            record(csv, N, "reg_tiling", var.label, 0, 0, 0,
                   s, gf, e, eps_of(N), occ, occ_pct, 0.0, 0.0, "pageable");
        }
        CUDA_CHECK(cudaFree(dA)); CUDA_CHECK(cudaFree(dB)); CUDA_CHECK(cudaFree(dC));
    }

    // ========================================================================
    // Phase K — Tensor Core TF32 / FP16
    // ========================================================================
    std::printf("\n=== Phase K: Tensor Core TF32 / FP16 (expected precision loss) ===\n");
    {
        std::vector<int> tc_sizes = {1024, 2048, 4096, BOUNDARY_N};
        for (int N : tc_sizes) {
            std::printf("\n-- N = %d%s --\n", N, (N == BOUNDARY_N) ? " (boundary, padded)" : "");
            const RefData& rd = ref.at(N);
            size_t bytes = static_cast<size_t>(N) * N * sizeof(float);
            float *dA, *dB, *dC;
            CUDA_CHECK(cudaMalloc(&dA, bytes));
            CUDA_CHECK(cudaMalloc(&dB, bytes));
            CUDA_CHECK(cudaMalloc(&dC, bytes));
            CUDA_CHECK(cudaMemcpy(dA, rd.hA.data(), bytes, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(dB, rd.hB.data(), bytes, cudaMemcpyHostToDevice));
            std::vector<float> hC(static_cast<size_t>(N) * N);

            // TF32
            {
                auto fn = [&]() { return launch_wmma_tf32(dA, dB, dC, N); };
                Stats s = measure_gpu(fn, 11, samples, {"K","tensor_core","wmma_tf32",N,0,0,0});
                CUDA_CHECK(cudaMemcpy(hC.data(), dC, bytes, cudaMemcpyDeviceToHost));
                AccErr e = accuracy(N, hC);
                double gf = gflops_of(N, s.mean);
                bool pass = (e.max_rel <= TF32_TOL);
                print_row(N, "wmma_tf32", s, gf, e, TF32_TOL, pass, "(expected precision loss)");
                record(csv, N, "tensor_core", "wmma_tf32", 0, 0, 0,
                       s, gf, e, TF32_TOL, -1, -1.0, 0.0, 0.0, "pageable");
            }
            // FP16
            {
                auto fn = [&]() { return launch_wmma_fp16(dA, dB, dC, N); };
                Stats s = measure_gpu(fn, 11, samples, {"K","tensor_core","wmma_fp16",N,0,0,0});
                CUDA_CHECK(cudaMemcpy(hC.data(), dC, bytes, cudaMemcpyDeviceToHost));
                AccErr e = accuracy(N, hC);
                double gf = gflops_of(N, s.mean);
                bool pass = (e.max_rel <= FP16_TOL);
                print_row(N, "wmma_fp16", s, gf, e, FP16_TOL, pass, "(expected precision loss)");
                record(csv, N, "tensor_core", "wmma_fp16", 0, 0, 0,
                       s, gf, e, FP16_TOL, -1, -1.0, 0.0, 0.0, "pageable");
            }
            CUDA_CHECK(cudaFree(dA)); CUDA_CHECK(cudaFree(dB)); CUDA_CHECK(cudaFree(dC));
        }
    }

    // ========================================================================
    // Phase L — cuBLAS ceiling
    // ========================================================================
    std::printf("\n=== Phase L: cuBLAS FP32 / TF32 / FP16 ceiling ===\n");
    {
        cublasHandle_t handle;
        if (cublasCreate(&handle) != CUBLAS_STATUS_SUCCESS) {
            std::fprintf(stderr, "[ERROR] cublasCreate failed\n");
            return 1;
        }
        struct CublasVar {
            const char* label;
            double tol;
            float (*fn)(cublasHandle_t, const float*, const float*, float*, int);
        };
        std::vector<CublasVar> cvars = {
            {"cublas_fp32", 0.0, cublas_gemm_fp32},  // tol filled per-N below
            {"cublas_tf32", TF32_TOL, cublas_gemm_tf32},
            {"cublas_fp16", FP16_TOL, cublas_gemm_fp16},
        };
        for (int N : main_sizes) {
            std::printf("\n-- N = %d --\n", N);
            const RefData& rd = ref.at(N);
            size_t bytes = static_cast<size_t>(N) * N * sizeof(float);
            float *dA, *dB, *dC;
            CUDA_CHECK(cudaMalloc(&dA, bytes));
            CUDA_CHECK(cudaMalloc(&dB, bytes));
            CUDA_CHECK(cudaMalloc(&dC, bytes));
            CUDA_CHECK(cudaMemcpy(dA, rd.hA.data(), bytes, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(dB, rd.hB.data(), bytes, cudaMemcpyHostToDevice));
            std::vector<float> hC(static_cast<size_t>(N) * N);

            for (auto& cv : cvars) {
                double tol = (std::strcmp(cv.label, "cublas_fp32") == 0) ? eps_of(N) : cv.tol;
                auto fn = [&]() { return cv.fn(handle, dA, dB, dC, N); };
                Stats s = measure_gpu(fn, 11, samples, {"L","cublas_ref",cv.label,N,0,0,0});
                CUDA_CHECK(cudaMemcpy(hC.data(), dC, bytes, cudaMemcpyDeviceToHost));
                AccErr e = accuracy(N, hC);
                double gf = gflops_of(N, s.mean);
                bool pass = (e.max_rel <= tol);
                const char* note = (std::strcmp(cv.label, "cublas_fp32") == 0) ? "" : "(expected precision loss)";
                print_row(N, cv.label, s, gf, e, tol, pass, note);
                record(csv, N, "cublas_ref", cv.label, 0, 0, 0,
                       s, gf, e, tol, -1, -1.0, 0.0, 0.0, "pageable");
            }
            CUDA_CHECK(cudaFree(dA)); CUDA_CHECK(cudaFree(dB)); CUDA_CHECK(cudaFree(dC));
        }
        cublasDestroy(handle);
    }

    // ========================================================================
    // Phase M — async stream overlap (end-to-end wall time)
    // ========================================================================
    std::printf("\n=== Phase M: async stream overlap (end-to-end wall time, pinned host) ===\n");
    {
        std::vector<int> stream_sizes = {2048, 4096};
        struct StreamVar { const char* label; int nStreams; };
        std::vector<StreamVar> svars = {
            {"stream_seq", 1}, {"stream_2s", 2}, {"stream_4s", 4},
        };
        for (int N : stream_sizes) {
            std::printf("\n-- N = %d --\n", N);
            const RefData& rd = ref.at(N);
            size_t bytes = static_cast<size_t>(N) * N * sizeof(float);
            float *hA, *hB, *hC;
            CUDA_CHECK(cudaMallocHost(&hA, bytes));
            CUDA_CHECK(cudaMallocHost(&hB, bytes));
            CUDA_CHECK(cudaMallocHost(&hC, bytes));
            std::memcpy(hA, rd.hA.data(), bytes);
            std::memcpy(hB, rd.hB.data(), bytes);

            for (auto& sv : svars) {
                // warm up the pipeline once, then time several reps (v4: 16→drop→15).
                run_streamed_matmul(hA, hB, hC, N, sv.nStreams, DEFAULT_TILE);
                std::vector<double> walls;
                const int reps = 16;
                for (int r = 0; r < reps; ++r)
                    walls.push_back(static_cast<double>(
                        run_streamed_matmul(hA, hB, hC, N, sv.nStreams, DEFAULT_TILE)));
                std::vector<double> kept = drop_first(walls);
                Stats s = compute_stats(kept);
                samples.write_samples({"M","stream_overlap",sv.label,N,DEFAULT_TILE,0,sv.nStreams},
                                      "time_ms", kept, s);
                std::vector<float> hCv(hC, hC + static_cast<size_t>(N) * N);
                AccErr e = acc_vs_fp32(hCv.data(), rd.hC_tiled.data(), N);
                double gf = gflops_of(N, s.mean); // end-to-end GFLOPS
                bool pass = (e.max_rel <= eps_of(N));
                print_row(N, sv.label, s, gf, e, eps_of(N), pass, "(end-to-end wall)");
                if (!pass)
                    std::fprintf(stderr, "[WARN] %s result mismatch at N=%d (rel=%.3e)\n",
                                 sv.label, N, e.max_rel);
                record(csv, N, "stream_overlap", sv.label, DEFAULT_TILE, 0, sv.nStreams,
                       s, gf, e, eps_of(N), -1, -1.0, 0.0, 0.0, "pinned");
            }
            CUDA_CHECK(cudaFreeHost(hA));
            CUDA_CHECK(cudaFreeHost(hB));
            CUDA_CHECK(cudaFreeHost(hC));
        }
    }

    std::printf("\nAll micro-arch experiments finished. Results saved to results/results_microarch.csv\n");
    return 0;
}
