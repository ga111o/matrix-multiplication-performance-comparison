#ifndef UTILS_H
#define UTILS_H

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#define CUDA_CHECK(x) do { cudaError_t e = (x); \
  if (e != cudaSuccess) { \
    fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); \
    std::exit(1); } } while(0)

struct Stats {
    double mean;
    double std;
    double min;
    double max;
    double median;
    double ci95_low;
    double ci95_high;
    int runs;
    // --- v4 (repeated-measure / GESD outlier) extensions ---
    double q1 = 0.0, q3 = 0.0, iqr = 0.0;   // linear-interpolation quartiles (box render)
    int    n_outliers = 0;                  // # outliers confirmed by Rosner's GESD
    double gesd_alpha = 0.05;               // significance level
    int    gesd_max_r = 0;                  // tested upper bound r = max(1, floor(n*0.3))
    double mean_filtered = 0.0, std_filtered = 0.0; // after outlier removal
    int    runs_filtered = 0;               // # inliers
    std::vector<char> outlier_mask;         // per-sample flag, in input order
};

void init_matrix(float* M, int N, unsigned int seed);

Stats compute_stats(const std::vector<double>& times_ms);

struct VerifyResult {
    double max_abs_err;
    double max_rel_err;
    double eps_used;
    bool passed;
};

struct ErrorStats {
    double max_abs_err;
    double max_rel_err;
    double mean_abs_err;
    double p99_abs_err;
};

VerifyResult verify(const float* C_gpu, const float* C_ref, int N);

ErrorStats compute_error_stats(const float* C_gpu, const float* C_ref, int N);

// Compare GPU FP32 results against a CPU FP64-accumulated reference.
// Returns max relative error vs FP64 reference.
double verify_fp64(const float* C_gpu, const double* C_ref_fp64, int N);

// Extended CSV row payload — fields not used by a row can be left empty.
struct RowExtras {
    std::string config_label;       // e.g. "tiled_pad", "naive_b8x32"
    int    occupancy_blocks = -1;   // -1 means "not measured"
    double occupancy_pct    = -1.0; // -1 means "not measured"
    double mean_abs_err     = -1.0;
    double p99_abs_err      = -1.0;
    std::string host_alloc_mode;    // "pageable" / "pinned" / ""
    double max_rel_err_vs_fp64 = -1.0; // -1 means "not computed"
};

// Identifies one measured series when dumping raw per-run samples.
struct SampleKey {
    std::string phase;          // e.g. "A", "C", "H", "M"
    std::string impl;           // e.g. "naive", "tiled", "serial", "transfer_compare"
    std::string config_label;   // e.g. "tiled_default", "tiled_pinned_transfer"
    int N = 0;
    int tile = 0;
    int block_x = 0;
    int block_y = 0;
};

// Writes raw per-run samples in long format so post-hoc box-plots / outlier
// marking are possible. One row per (series, run_index); is_outlier mirrors the
// GESD flag computed in compute_stats (Stats::outlier_mask).
class SampleWriter {
public:
    explicit SampleWriter(const std::string& path);
    ~SampleWriter();
    void write_header();
    void write_samples(const SampleKey& key, const std::string& metric,
                       const std::vector<double>& samples, const Stats& s);
private:
    FILE* fp_;
};

class CSVWriter {
public:
    explicit CSVWriter(const std::string& path);
    ~CSVWriter();
    void write_header();
    // Backward-compatible (v1) row — fills new v2 columns with empty strings.
    void write_row(int N, const std::string& impl, int tile, int block_x, int block_y,
                   const Stats& s, double h2d_ms, double d2h_ms, double gflops,
                   const VerifyResult& v);
    // v2 extended row — accepts RowExtras for new columns.
    void write_row_ext(int N, const std::string& impl, int tile, int block_x, int block_y,
                       const Stats& s, double h2d_ms, double d2h_ms, double gflops,
                       const VerifyResult& v, const RowExtras& ex);
private:
    FILE* fp_;
};

#endif
