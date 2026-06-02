#include "utils.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <random>
#include <vector>

void init_matrix(float* M, int N, unsigned int seed) {
    std::mt19937 gen(seed);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    const int total = N * N;
    for (int i = 0; i < total; ++i) {
        M[i] = dist(gen);
    }
}

// Linear-interpolation percentile on an already-sorted vector. p in [0,100].
static double percentile(const std::vector<double>& sorted, double p) {
    if (sorted.empty()) return 0.0;
    if (sorted.size() == 1) return sorted[0];
    double rank = (p / 100.0) * (static_cast<double>(sorted.size()) - 1.0);
    size_t lo = static_cast<size_t>(std::floor(rank));
    size_t hi = static_cast<size_t>(std::ceil(rank));
    double frac = rank - static_cast<double>(lo);
    return sorted[lo] + frac * (sorted[hi] - sorted[lo]);
}

// Inverse standard-normal CDF (Acklam's rational approximation, ~1e-9 abs err).
static double normal_ppf(double p) {
    if (p <= 0.0) return -INFINITY;
    if (p >= 1.0) return  INFINITY;
    static const double a[] = {-3.969683028665376e+01, 2.209460984245205e+02,
        -2.759285104469687e+02, 1.383577518672690e+02, -3.066479806614716e+01,
         2.506628277459239e+00};
    static const double b[] = {-5.447609879822406e+01, 1.615858368580409e+02,
        -1.556989798598866e+02, 6.680131188771972e+01, -1.328068155288572e+01};
    static const double c[] = {-7.784894002430293e-03, -3.223964580411365e-01,
        -2.400758277161838e+00, -2.549732539343734e+00, 4.374664141464968e+00,
         2.938163982698783e+00};
    static const double d[] = { 7.784695709041462e-03, 3.224671290700398e-01,
         2.445134137142996e+00, 3.754408661907416e+00};
    const double p_low = 0.02425, p_high = 1.0 - 0.02425;
    double q, r, x;
    if (p < p_low) {
        q = std::sqrt(-2.0 * std::log(p));
        x = (((((c[0]*q + c[1])*q + c[2])*q + c[3])*q + c[4])*q + c[5]) /
            ((((d[0]*q + d[1])*q + d[2])*q + d[3])*q + 1.0);
    } else if (p <= p_high) {
        q = p - 0.5; r = q * q;
        x = (((((a[0]*r + a[1])*r + a[2])*r + a[3])*r + a[4])*r + a[5]) * q /
            (((((b[0]*r + b[1])*r + b[2])*r + b[3])*r + b[4])*r + 1.0);
    } else {
        q = std::sqrt(-2.0 * std::log(1.0 - p));
        x = -(((((c[0]*q + c[1])*q + c[2])*q + c[3])*q + c[4])*q + c[5]) /
             ((((d[0]*q + d[1])*q + d[2])*q + d[3])*q + 1.0);
    }
    return x;
}

// Inverse Student-t CDF via normal quantile + Cornish-Fisher expansion.
// Accurate enough for GESD critical values (df >= ~8, p near 1) without Boost.
static double student_t_ppf(double p, double df) {
    if (df <= 0.0) return normal_ppf(p);
    double z = normal_ppf(p);
    double g1 = (z*z*z + z) / 4.0;
    double g2 = (5.0*std::pow(z,5) + 16.0*std::pow(z,3) + 3.0*z) / 96.0;
    double g3 = (3.0*std::pow(z,7) + 19.0*std::pow(z,5) + 17.0*std::pow(z,3) - 15.0*z) / 384.0;
    double g4 = (79.0*std::pow(z,9) + 776.0*std::pow(z,7) + 1482.0*std::pow(z,5)
                 - 1920.0*std::pow(z,3) - 945.0*z) / 92160.0;
    return z + g1/df + g2/(df*df) + g3/(df*df*df) + g4/(df*df*df*df);
}

Stats compute_stats(const std::vector<double>& times_ms) {
    Stats s{};
    s.runs = static_cast<int>(times_ms.size());
    if (s.runs == 0) return s;

    double sum = std::accumulate(times_ms.begin(), times_ms.end(), 0.0);
    s.mean = sum / s.runs;

    double sq_sum = 0.0;
    for (double t : times_ms) sq_sum += (t - s.mean) * (t - s.mean);
    s.std = (s.runs > 1) ? std::sqrt(sq_sum / (s.runs - 1)) : 0.0;

    auto mn = std::min_element(times_ms.begin(), times_ms.end());
    auto mx = std::max_element(times_ms.begin(), times_ms.end());
    s.min = *mn;
    s.max = *mx;

    std::vector<double> sorted = times_ms;
    std::sort(sorted.begin(), sorted.end());
    if (s.runs % 2 == 0) {
        s.median = 0.5 * (sorted[s.runs / 2 - 1] + sorted[s.runs / 2]);
    } else {
        s.median = sorted[s.runs / 2];
    }

    // Quartiles / IQR (linear interpolation) — for box-plot rendering only,
    // not used for the GESD outlier decision below.
    s.q1  = percentile(sorted, 25.0);
    s.q3  = percentile(sorted, 75.0);
    s.iqr = s.q3 - s.q1;

    // Normal-approximation 95% CI of the mean (z = 1.96).
    // Only meaningful with enough samples; for small samples we still emit it
    // for completeness, but analysis scripts only consume rows with runs >= 30.
    if (s.runs > 1) {
        double sem = s.std / std::sqrt(static_cast<double>(s.runs));
        s.ci95_low  = s.mean - 1.96 * sem;
        s.ci95_high = s.mean + 1.96 * sem;
    } else {
        s.ci95_low  = s.mean;
        s.ci95_high = s.mean;
    }

    // --- Rosner's Generalized ESD (GESD) outlier test ---
    // Defaults: alpha=0.05, r = max(1, floor(n*0.3)). Skipped for n < 7 where the
    // test has little power (small-sample limitation noted in the report).
    s.gesd_alpha = 0.05;
    s.outlier_mask.assign(s.runs, 0);
    s.mean_filtered  = s.mean;
    s.std_filtered   = s.std;
    s.runs_filtered  = s.runs;
    s.n_outliers     = 0;
    const int n = s.runs;
    if (n >= 7) {
        int r = std::max(1, static_cast<int>(std::floor(n * 0.3)));
        if (r > n - 2) r = n - 2;           // keep df = n-i-1 >= 1
        s.gesd_max_r = r;
        std::vector<char> active(n, 1);
        std::vector<int>  removed;          // original indices in removal order
        std::vector<double> Rstat(r + 1, 0.0), lambda(r + 1, 0.0);
        for (int i = 1; i <= r; ++i) {
            // mean / std over the currently active set (size = n - i + 1)
            int m = 0; double mu = 0.0;
            for (int j = 0; j < n; ++j) if (active[j]) { mu += times_ms[j]; ++m; }
            if (m < 2) { r = i - 1; break; }
            mu /= m;
            double sd2 = 0.0;
            for (int j = 0; j < n; ++j) if (active[j]) sd2 += (times_ms[j]-mu)*(times_ms[j]-mu);
            double sd = std::sqrt(sd2 / (m - 1));
            if (sd <= 0.0) { r = i - 1; break; }   // all remaining equal: no outliers
            int    jmax = -1; double dmax = -1.0;
            for (int j = 0; j < n; ++j) if (active[j]) {
                double dev = std::fabs(times_ms[j] - mu);
                if (dev > dmax) { dmax = dev; jmax = j; }
            }
            Rstat[i] = dmax / sd;
            double df = static_cast<double>(n - i - 1);
            double p  = 1.0 - s.gesd_alpha / (2.0 * (n - i + 1));
            double t  = student_t_ppf(p, df);
            lambda[i] = ((n - i) * t) /
                        std::sqrt((df + t*t) * static_cast<double>(n - i + 1));
            active[jmax] = 0;
            removed.push_back(jmax);
        }
        int n_out = 0;
        for (int i = 1; i <= r; ++i) if (Rstat[i] > lambda[i]) n_out = i;
        s.n_outliers = n_out;
        for (int i = 0; i < n_out; ++i) s.outlier_mask[removed[i]] = 1;

        if (n_out > 0) {
            double fsum = 0.0; int fn = 0;
            for (int j = 0; j < n; ++j) if (!s.outlier_mask[j]) { fsum += times_ms[j]; ++fn; }
            double fmean = (fn > 0) ? fsum / fn : s.mean;
            double fsq = 0.0;
            for (int j = 0; j < n; ++j) if (!s.outlier_mask[j]) fsq += (times_ms[j]-fmean)*(times_ms[j]-fmean);
            s.mean_filtered = fmean;
            s.std_filtered  = (fn > 1) ? std::sqrt(fsq / (fn - 1)) : 0.0;
            s.runs_filtered = fn;
        }
    } else {
        s.gesd_max_r = 0;
    }
    return s;
}

VerifyResult verify(const float* C_gpu, const float* C_ref, int N) {
    VerifyResult v{};
    double max_abs = 0.0;
    double ref_max = 0.0;
    const int total = N * N;
    for (int i = 0; i < total; ++i) {
        double a = static_cast<double>(C_gpu[i]);
        double b = static_cast<double>(C_ref[i]);
        double abs_err = std::fabs(a - b);
        if (abs_err > max_abs) max_abs = abs_err;
        double ab = std::fabs(b);
        if (ab > ref_max) ref_max = ab;
    }
    double denom = std::max(ref_max, 1e-6);
    v.max_abs_err = max_abs;
    v.max_rel_err = max_abs / denom;
    v.eps_used = std::max(1e-4, static_cast<double>(N) * 1e-7);
    v.passed = (v.max_rel_err <= v.eps_used);
    return v;
}

ErrorStats compute_error_stats(const float* C_gpu, const float* C_ref, int N) {
    ErrorStats st{};
    const int total = N * N;
    std::vector<double> abs_errs;
    abs_errs.reserve(total);
    double sum_abs = 0.0;
    double max_abs = 0.0;
    double ref_max = 0.0;
    for (int i = 0; i < total; ++i) {
        double a = static_cast<double>(C_gpu[i]);
        double b = static_cast<double>(C_ref[i]);
        double e = std::fabs(a - b);
        abs_errs.push_back(e);
        sum_abs += e;
        if (e > max_abs) max_abs = e;
        double ab = std::fabs(b);
        if (ab > ref_max) ref_max = ab;
    }
    st.max_abs_err  = max_abs;
    st.mean_abs_err = sum_abs / total;
    double denom = std::max(ref_max, 1e-6);
    st.max_rel_err = max_abs / denom;
    // p99 abs err: 99th-percentile element-wise abs error
    std::sort(abs_errs.begin(), abs_errs.end());
    size_t idx = static_cast<size_t>(0.99 * (abs_errs.size() - 1));
    st.p99_abs_err = abs_errs[idx];
    return st;
}

double verify_fp64(const float* C_gpu, const double* C_ref_fp64, int N) {
    const int total = N * N;
    double max_abs = 0.0;
    double ref_max = 0.0;
    for (int i = 0; i < total; ++i) {
        double a = static_cast<double>(C_gpu[i]);
        double b = C_ref_fp64[i];
        double e = std::fabs(a - b);
        if (e > max_abs) max_abs = e;
        double ab = std::fabs(b);
        if (ab > ref_max) ref_max = ab;
    }
    double denom = std::max(ref_max, 1e-6);
    return max_abs / denom;
}

CSVWriter::CSVWriter(const std::string& path) {
    fp_ = std::fopen(path.c_str(), "w");
    if (!fp_) {
        fprintf(stderr, "Cannot open CSV file: %s\n", path.c_str());
        std::exit(1);
    }
}

CSVWriter::~CSVWriter() {
    if (fp_) std::fclose(fp_);
}

void CSVWriter::write_header() {
    std::fprintf(fp_,
        "N,impl,tile,block_x,block_y,runs,mean_ms,std_ms,min_ms,max_ms,median_ms,"
        "h2d_ms,d2h_ms,gflops,max_abs_err,max_rel_err,eps_used,passed,"
        "config_label,occupancy_blocks,occupancy_pct,mean_abs_err,p99_abs_err,"
        "ci95_low_ms,ci95_high_ms,host_alloc_mode,max_rel_err_vs_fp64,"
        "q1_ms,q3_ms,iqr_ms,n_outliers,mean_filtered_ms,std_filtered_ms\n");
    std::fflush(fp_);
}

static void write_row_impl(FILE* fp,
                           int N, const std::string& impl, int tile, int block_x, int block_y,
                           const Stats& s, double h2d_ms, double d2h_ms, double gflops,
                           const VerifyResult& v, const RowExtras& ex) {
    // v1 columns
    std::fprintf(fp,
        "%d,%s,%d,%d,%d,%d,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.3f,%.6e,%.6e,%.6e,%d,",
        N, impl.c_str(), tile, block_x, block_y, s.runs,
        s.mean, s.std, s.min, s.max, s.median,
        h2d_ms, d2h_ms, gflops,
        v.max_abs_err, v.max_rel_err, v.eps_used, v.passed ? 1 : 0);
    // v2 columns — use empty string when unset
    // config_label
    std::fprintf(fp, "%s,", ex.config_label.c_str());
    // occupancy_blocks
    if (ex.occupancy_blocks >= 0) std::fprintf(fp, "%d,", ex.occupancy_blocks);
    else                          std::fprintf(fp, ",");
    // occupancy_pct
    if (ex.occupancy_pct >= 0.0)  std::fprintf(fp, "%.3f,", ex.occupancy_pct);
    else                          std::fprintf(fp, ",");
    // mean_abs_err
    if (ex.mean_abs_err >= 0.0)   std::fprintf(fp, "%.6e,", ex.mean_abs_err);
    else                          std::fprintf(fp, ",");
    // p99_abs_err
    if (ex.p99_abs_err >= 0.0)    std::fprintf(fp, "%.6e,", ex.p99_abs_err);
    else                          std::fprintf(fp, ",");
    // ci95_low_ms / ci95_high_ms — emit only when runs >= 30 (otherwise
    // they're an artefact of the normal approximation on small samples).
    if (s.runs >= 30) {
        std::fprintf(fp, "%.6f,%.6f,", s.ci95_low, s.ci95_high);
    } else {
        std::fprintf(fp, ",,");
    }
    // host_alloc_mode
    std::fprintf(fp, "%s,", ex.host_alloc_mode.c_str());
    // max_rel_err_vs_fp64
    if (ex.max_rel_err_vs_fp64 >= 0.0) std::fprintf(fp, "%.6e,", ex.max_rel_err_vs_fp64);
    else                                std::fprintf(fp, ",");
    // --- v4 columns: quartiles + GESD outlier summary (always at the tail) ---
    std::fprintf(fp, "%.6f,%.6f,%.6f,%d,%.6f,%.6f\n",
                 s.q1, s.q3, s.iqr, s.n_outliers, s.mean_filtered, s.std_filtered);
    std::fflush(fp);
}

void CSVWriter::write_row(int N, const std::string& impl, int tile, int block_x, int block_y,
                          const Stats& s, double h2d_ms, double d2h_ms, double gflops,
                          const VerifyResult& v) {
    RowExtras ex;
    write_row_impl(fp_, N, impl, tile, block_x, block_y, s, h2d_ms, d2h_ms, gflops, v, ex);
}

void CSVWriter::write_row_ext(int N, const std::string& impl, int tile, int block_x, int block_y,
                              const Stats& s, double h2d_ms, double d2h_ms, double gflops,
                              const VerifyResult& v, const RowExtras& ex) {
    write_row_impl(fp_, N, impl, tile, block_x, block_y, s, h2d_ms, d2h_ms, gflops, v, ex);
}

// ---------------------------------------------------------------------------
// SampleWriter — raw per-run samples in long format.
// ---------------------------------------------------------------------------
SampleWriter::SampleWriter(const std::string& path) {
    fp_ = std::fopen(path.c_str(), "w");
    if (!fp_) {
        fprintf(stderr, "Cannot open samples file: %s\n", path.c_str());
        std::exit(1);
    }
    write_header();
}

SampleWriter::~SampleWriter() {
    if (fp_) std::fclose(fp_);
}

void SampleWriter::write_header() {
    std::fprintf(fp_,
        "phase,impl,config_label,N,tile,block_x,block_y,metric,run_index,value,is_outlier\n");
    std::fflush(fp_);
}

void SampleWriter::write_samples(const SampleKey& key, const std::string& metric,
                                 const std::vector<double>& samples, const Stats& s) {
    const bool have_mask = (s.outlier_mask.size() == samples.size());
    for (size_t i = 0; i < samples.size(); ++i) {
        int is_out = have_mask ? static_cast<int>(s.outlier_mask[i]) : 0;
        std::fprintf(fp_, "%s,%s,%s,%d,%d,%d,%d,%s,%zu,%.6f,%d\n",
                     key.phase.c_str(), key.impl.c_str(), key.config_label.c_str(),
                     key.N, key.tile, key.block_x, key.block_y,
                     metric.c_str(), i, samples[i], is_out);
    }
    std::fflush(fp_);
}
