// Standalone D2D bandwidth benchmark — built as its own executable so it
// can be re-run independently of the main matmul driver (e.g. for sanity
// checks after a thermal-stress event).
//
// Build:  nvcc -O3 -std=c++17 -arch=native src/bench_bandwidth.cu -o bench_bw
// Run:    ./bench_bw                 (defaults: 256MB, 20 repeats)
//         ./bench_bw 1024 50         (1024MB, 50 repeats)
//         ./bench_bw 256 50 bw.csv   (also dump per-iteration GB/s samples to bw.csv)
//
// Note: this file deliberately duplicates the measurement loop instead of
// linking against matmul_gpu.o — the design calls for a *separate* compilation
// unit so that breakage in the matmul source tree does not block the BW probe.
// It therefore re-implements the small statistics it needs (percentile, inverse
// Student-t, Rosner's GESD) inline rather than pulling in utils.cpp.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include <cuda_runtime.h>

#define BW_CHECK(x) do { cudaError_t e = (x); \
  if (e != cudaSuccess) { \
    std::fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); \
    std::exit(1); } } while(0)

// ---------------------------------------------------------------------------
// Inline statistics (mirrors utils.cpp so flags match the main driver).
// ---------------------------------------------------------------------------
static double percentile(const std::vector<double>& sorted, double p) {
    if (sorted.empty()) return 0.0;
    if (sorted.size() == 1) return sorted[0];
    double rank = (p / 100.0) * (static_cast<double>(sorted.size()) - 1.0);
    size_t lo = static_cast<size_t>(std::floor(rank));
    size_t hi = static_cast<size_t>(std::ceil(rank));
    return sorted[lo] + (rank - lo) * (sorted[hi] - sorted[lo]);
}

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
        x = (((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) /
            ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1.0);
    } else if (p <= p_high) {
        q = p - 0.5; r = q * q;
        x = (((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5]) * q /
            (((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1.0);
    } else {
        q = std::sqrt(-2.0 * std::log(1.0 - p));
        x = -(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) /
             ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1.0);
    }
    return x;
}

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

struct BwStats {
    double mean = 0, std = 0, median = 0, q1 = 0, q3 = 0, iqr = 0;
    double mean_filtered = 0, std_filtered = 0;
    int    n = 0, n_outliers = 0, gesd_max_r = 0;
    std::vector<char> outlier_mask;
};

// Rosner's GESD (alpha=0.05, r=max(1,floor(n*0.3))) + summary stats.
static BwStats compute_bw_stats(const std::vector<double>& x) {
    BwStats s;
    s.n = static_cast<int>(x.size());
    if (s.n == 0) return s;
    double sum = 0; for (double v : x) sum += v;
    s.mean = sum / s.n;
    double sq = 0; for (double v : x) sq += (v - s.mean) * (v - s.mean);
    s.std = (s.n > 1) ? std::sqrt(sq / (s.n - 1)) : 0.0;
    std::vector<double> sorted = x;
    std::sort(sorted.begin(), sorted.end());
    s.median = percentile(sorted, 50.0);
    s.q1 = percentile(sorted, 25.0);
    s.q3 = percentile(sorted, 75.0);
    s.iqr = s.q3 - s.q1;
    s.outlier_mask.assign(s.n, 0);
    s.mean_filtered = s.mean; s.std_filtered = s.std;
    const double alpha = 0.05;
    const int n = s.n;
    if (n >= 7) {
        int r = std::max(1, static_cast<int>(std::floor(n * 0.3)));
        if (r > n - 2) r = n - 2;
        s.gesd_max_r = r;
        std::vector<char> active(n, 1);
        std::vector<int> removed;
        std::vector<double> R(r + 1, 0.0), lam(r + 1, 0.0);
        for (int i = 1; i <= r; ++i) {
            int m = 0; double mu = 0;
            for (int j = 0; j < n; ++j) if (active[j]) { mu += x[j]; ++m; }
            if (m < 2) { r = i - 1; break; }
            mu /= m;
            double sd2 = 0;
            for (int j = 0; j < n; ++j) if (active[j]) sd2 += (x[j]-mu)*(x[j]-mu);
            double sd = std::sqrt(sd2 / (m - 1));
            if (sd <= 0.0) { r = i - 1; break; }
            int jmax = -1; double dmax = -1;
            for (int j = 0; j < n; ++j) if (active[j]) {
                double dev = std::fabs(x[j] - mu);
                if (dev > dmax) { dmax = dev; jmax = j; }
            }
            R[i] = dmax / sd;
            double df = n - i - 1;
            double p = 1.0 - alpha / (2.0 * (n - i + 1));
            double t = student_t_ppf(p, df);
            lam[i] = ((n - i) * t) / std::sqrt((df + t*t) * (n - i + 1));
            active[jmax] = 0;
            removed.push_back(jmax);
        }
        int n_out = 0;
        for (int i = 1; i <= r; ++i) if (R[i] > lam[i]) n_out = i;
        s.n_outliers = n_out;
        for (int i = 0; i < n_out; ++i) s.outlier_mask[removed[i]] = 1;
        if (n_out > 0) {
            double fsum = 0; int fn = 0;
            for (int j = 0; j < n; ++j) if (!s.outlier_mask[j]) { fsum += x[j]; ++fn; }
            s.mean_filtered = (fn > 0) ? fsum / fn : s.mean;
            double fsq = 0;
            for (int j = 0; j < n; ++j) if (!s.outlier_mask[j]) fsq += (x[j]-s.mean_filtered)*(x[j]-s.mean_filtered);
            s.std_filtered = (fn > 1) ? std::sqrt(fsq / (fn - 1)) : 0.0;
        }
    }
    return s;
}

// Per-copy timed D2D bandwidth (warmup + drop-first) → per-iteration GB/s vector.
static std::vector<double> bench_d2d(size_t bytes, int repeats) {
    float* d_src = nullptr;
    float* d_dst = nullptr;
    BW_CHECK(cudaMalloc(&d_src, bytes));
    BW_CHECK(cudaMalloc(&d_dst, bytes));
    BW_CHECK(cudaMemcpy(d_dst, d_src, bytes, cudaMemcpyDeviceToDevice)); // warmup
    BW_CHECK(cudaDeviceSynchronize());

    cudaEvent_t ev_start, ev_stop;
    BW_CHECK(cudaEventCreate(&ev_start));
    BW_CHECK(cudaEventCreate(&ev_stop));
    const double gbytes = 2.0 * static_cast<double>(bytes) / (1024.0 * 1024.0 * 1024.0);

    std::vector<double> gbps;
    gbps.reserve(repeats);
    for (int i = 0; i < repeats; ++i) {
        BW_CHECK(cudaEventRecord(ev_start));
        BW_CHECK(cudaMemcpy(d_dst, d_src, bytes, cudaMemcpyDeviceToDevice));
        BW_CHECK(cudaEventRecord(ev_stop));
        BW_CHECK(cudaEventSynchronize(ev_stop));
        float ms = 0.0f;
        BW_CHECK(cudaEventElapsedTime(&ms, ev_start, ev_stop));
        if (ms > 0.0f) gbps.push_back(gbytes / (ms / 1000.0));
    }
    BW_CHECK(cudaEventDestroy(ev_start));
    BW_CHECK(cudaEventDestroy(ev_stop));
    BW_CHECK(cudaFree(d_src));
    BW_CHECK(cudaFree(d_dst));

    if (gbps.size() > 1) gbps.erase(gbps.begin()); // drop-first
    return gbps;
}

int main(int argc, char** argv) {
    int mb = (argc > 1) ? std::atoi(argv[1]) : 256;
    int repeats = (argc > 2) ? std::atoi(argv[2]) : 20;
    const char* csv_path = (argc > 3) ? argv[3] : nullptr;
    size_t bytes = static_cast<size_t>(mb) * 1024 * 1024;

    int dev_cnt = 0;
    cudaError_t err = cudaGetDeviceCount(&dev_cnt);
    if (err != cudaSuccess || dev_cnt == 0) {
        std::fprintf(stderr, "[bench_bw] No CUDA device available.\n");
        return 1;
    }
    cudaDeviceProp prop;
    BW_CHECK(cudaGetDeviceProperties(&prop, 0));

    std::printf("Device   : %s (CC %d.%d)\n", prop.name, prop.major, prop.minor);
    std::printf("Buffer   : %d MB  (%zu bytes)\n", mb, bytes);
    std::printf("Repeats  : %d (per-copy timed, drop-first)\n", repeats);

    std::vector<double> gbps = bench_d2d(bytes, repeats);
    BwStats s = compute_bw_stats(gbps);

    std::printf("D2D BW   : %.2f +/- %.2f GB/s   (median %.2f, IQR %.2f, n=%d)\n",
                s.mean, s.std, s.median, s.iqr, s.n);
    std::printf("Outliers : %d (GESD alpha=0.05, r=%d)\n", s.n_outliers, s.gesd_max_r);
    std::printf("Filtered : %.2f +/- %.2f GB/s   (mean after outlier removal)\n",
                s.mean_filtered, s.std_filtered);
    std::printf("Bus width: %d bits  (theoretical peak is GPU-spec-dependent — see datasheet)\n",
                prop.memoryBusWidth);

    if (csv_path) {
        FILE* fp = std::fopen(csv_path, "w");
        if (!fp) {
            std::fprintf(stderr, "[bench_bw] cannot open %s for writing\n", csv_path);
        } else {
            std::fprintf(fp, "run_index,gbps,is_outlier\n");
            const bool have_mask = (s.outlier_mask.size() == gbps.size());
            for (size_t i = 0; i < gbps.size(); ++i)
                std::fprintf(fp, "%zu,%.6f,%d\n", i, gbps[i],
                             have_mask ? static_cast<int>(s.outlier_mask[i]) : 0);
            std::fclose(fp);
            std::printf("Samples  : wrote %zu per-iteration rows to %s\n", gbps.size(), csv_path);
        }
    }
    return 0;
}
