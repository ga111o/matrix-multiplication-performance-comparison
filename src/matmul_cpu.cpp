#include "matmul_cpu.h"

#include <algorithm>
#include <cstring>

// ---- ijk (v1, cache-unfriendly B access) ----
void matmul_serial_ijk(const float* A, const float* B, float* C, int N) {
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            float sum = 0.0f;
            for (int k = 0; k < N; ++k) {
                sum += A[i * N + k] * B[k * N + j];
            }
            C[i * N + j] = sum;
        }
    }
}

// v1 entry kept for source-level compatibility.
void matmul_serial(const float* A, const float* B, float* C, int N) {
    matmul_serial_ijk(A, B, C, N);
}

// ---- ikj (cache-friendly: B and C rows accessed with stride 1) ----
void matmul_serial_ikj(const float* A, const float* B, float* C, int N) {
    std::memset(C, 0, sizeof(float) * static_cast<size_t>(N) * N);
    for (int i = 0; i < N; ++i) {
        for (int k = 0; k < N; ++k) {
            float a_ik = A[i * N + k];
            const float* b_row = &B[k * N];
            float* c_row = &C[i * N];
            for (int j = 0; j < N; ++j) {
                c_row[j] += a_ik * b_row[j];
            }
        }
    }
}

// ---- jki (worst case: both A and C accessed column-wise) ----
void matmul_serial_jki(const float* A, const float* B, float* C, int N) {
    std::memset(C, 0, sizeof(float) * static_cast<size_t>(N) * N);
    for (int j = 0; j < N; ++j) {
        for (int k = 0; k < N; ++k) {
            float b_kj = B[k * N + j];
            for (int i = 0; i < N; ++i) {
                C[i * N + j] += A[i * N + k] * b_kj;
            }
        }
    }
}

// ---- 6-loop cache blocking with inner ikj (BLOCK=64 default) ----
void matmul_serial_blocked(const float* A, const float* B, float* C, int N, int BLOCK) {
    std::memset(C, 0, sizeof(float) * static_cast<size_t>(N) * N);
    for (int ii = 0; ii < N; ii += BLOCK) {
        int iimax = std::min(ii + BLOCK, N);
        for (int kk = 0; kk < N; kk += BLOCK) {
            int kkmax = std::min(kk + BLOCK, N);
            for (int jj = 0; jj < N; jj += BLOCK) {
                int jjmax = std::min(jj + BLOCK, N);
                for (int i = ii; i < iimax; ++i) {
                    for (int k = kk; k < kkmax; ++k) {
                        float a_ik = A[i * N + k];
                        const float* b_row = &B[k * N];
                        float* c_row = &C[i * N];
                        for (int j = jj; j < jjmax; ++j) {
                            c_row[j] += a_ik * b_row[j];
                        }
                    }
                }
            }
        }
    }
}

// ---- FP64 reference (ikj order to keep cache reasonable, but accumulator
// remains the C entry, so order of additions still differs from FP32 ijk;
// that's intentional — we want a "more accurate" double accumulator to gauge
// GPU FP32 absolute drift). ----
void matmul_serial_fp64(const float* A, const float* B, double* C_d64, int N) {
    std::memset(C_d64, 0, sizeof(double) * static_cast<size_t>(N) * N);
    for (int i = 0; i < N; ++i) {
        for (int k = 0; k < N; ++k) {
            double a_ik = static_cast<double>(A[i * N + k]);
            const float* b_row = &B[k * N];
            double* c_row = &C_d64[i * N];
            for (int j = 0; j < N; ++j) {
                c_row[j] += a_ik * static_cast<double>(b_row[j]);
            }
        }
    }
}
