#ifndef MATMUL_CPU_H
#define MATMUL_CPU_H

// v1 — standard ijk loop (B accessed column-stride). Kept under the original
// name for source-level compatibility.
void matmul_serial(const float* A, const float* B, float* C, int N);

// v2 — explicit-name variants for the loop-order ablation (Table 6).
void matmul_serial_ijk    (const float* A, const float* B, float* C, int N);
void matmul_serial_ikj    (const float* A, const float* B, float* C, int N);
void matmul_serial_jki    (const float* A, const float* B, float* C, int N);
void matmul_serial_blocked(const float* A, const float* B, float* C, int N, int BLOCK = 64);

// FP64 reference: GPU FP32 outputs are compared against this for the
// "max_rel_err_vs_fp64" CSV column. Never time-measured.
void matmul_serial_fp64   (const float* A, const float* B, double* C_d64, int N);

#endif
