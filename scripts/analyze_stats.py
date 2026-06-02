#!/usr/bin/env python3
"""Statistical robustness analysis for v2 results.

Usage:
    python scripts/analyze_stats.py results/results_run1.csv [results/results_run2.csv ...]

Outputs (to stdout):
    * 95% CI for BIG_STATS rows (naive_big / tiled_big) — pulled from CSV columns.
    * Log-log slope of mean_ms vs N for serial / naive / tiled.
    * run-to-run mean / std / CoV (coefficient of variation) across the
      provided run files, for N=1024 and N=2048 (naive and tiled defaults).
"""

import os
import sys

import numpy as np
import pandas as pd


def loglog_slope(xs, ys):
    xs = np.asarray(xs, dtype=float)
    ys = np.asarray(ys, dtype=float)
    mask = (xs > 0) & (ys > 0) & np.isfinite(ys)
    if mask.sum() < 2:
        return float("nan")
    return float(np.polyfit(np.log(xs[mask]), np.log(ys[mask]), 1)[0])


def report_ci(df):
    big = df[df["impl"].isin(["naive_big", "tiled_big"])]
    if big.empty:
        print("[CI] No BIG_STATS rows in this CSV (run with BIG_STATS=1).")
        return
    print("\n[CI] 95% CI of mean_ms for BIG_STATS rows:")
    cols = ["N", "impl", "config_label", "runs", "mean_ms", "std_ms",
            "ci95_low_ms", "ci95_high_ms"]
    available = [c for c in cols if c in big.columns]
    print(big[available].to_string(index=False))


def report_slopes(df):
    print("\n[Slope] log-log slope of mean_ms vs N (lower-bound for O(N^k)):")
    # Small N (≤128) is dominated by ~3 μs launch overhead for the GPU kernels,
    # which flattens the apparent slope. We report both "all N" and "N≥256" to
    # surface that effect rather than hide it.
    for impl in ["serial", "naive", "tiled"]:
        sub = df[df["impl"] == impl].sort_values("N")
        if sub.empty:
            continue
        s_all = loglog_slope(sub["N"].values, sub["mean_ms"].values)
        sub_big = sub[sub["N"] >= 256]
        s_big = loglog_slope(sub_big["N"].values, sub_big["mean_ms"].values) if not sub_big.empty else float("nan")
        print(f"  {impl:8s}  all-N slope ≈ {s_all:.3f}  ({len(sub):2d} pts)   "
              f"N≥256 slope ≈ {s_big:.3f}  ({len(sub_big):2d} pts)")


def report_outliers(df, samples_df=None):
    """GESD outlier summary per measurement (α=0.05, r=max(1,floor(n*0.3)))."""
    print("\n[GESD] Outlier summary (Rosner's Generalized ESD, α=0.05):")
    if "n_outliers" not in df.columns:
        print("  CSV has no n_outliers column (rebuild with the v4 driver).")
        return
    sub = df[df["runs"] >= 7].copy()
    if sub.empty:
        print("  No rows with runs >= 7 (GESD is skipped for small samples).")
        return
    sub = sub.sort_values(["impl", "N"])
    print(f"  {'impl':16s} {'config':24s} {'N':>5s} {'runs':>4s} {'r':>3s} "
          f"{'n_out':>5s} {'pct':>6s} {'mean':>12s} {'mean_filt':>12s} {'Δ%':>7s}")
    n_flagged = 0
    for _, r in sub.iterrows():
        runs = int(r["runs"])
        n_out = int(r.get("n_outliers", 0) or 0)
        rmax = max(1, int(runs * 0.3))
        pct = 100.0 * n_out / runs if runs else 0.0
        mean = float(r.get("mean_ms", float("nan")))
        mfilt = float(r.get("mean_filtered_ms", mean))
        dpct = 100.0 * (mfilt - mean) / mean if mean else 0.0
        if n_out > 0:
            n_flagged += 1
        cfg = str(r.get("config_label", ""))[:24]
        print(f"  {str(r['impl'])[:16]:16s} {cfg:24s} {int(r['N']):5d} {runs:4d} {rmax:3d} "
              f"{n_out:5d} {pct:5.1f}% {mean:12.5f} {mfilt:12.5f} {dpct:7.3f}")
    print(f"  → {n_flagged} measurement(s) with at least one GESD outlier "
          f"(of {len(sub)} eligible rows).")

    if samples_df is not None and "is_outlier" in samples_df.columns:
        flagged = int(samples_df["is_outlier"].sum())
        total = len(samples_df)
        print(f"  [samples.csv cross-check] {flagged} of {total} raw samples "
              f"flagged is_outlier=1.")


def report_run3(paths):
    if len(paths) < 2:
        print("\n[Run3] Only one CSV supplied — skipping run-to-run analysis.")
        return
    print(f"\n[Run3] Loading {len(paths)} CSVs for run-to-run robustness:")
    dfs = []
    for p in paths:
        if not os.path.exists(p):
            print(f"  [missing] {p}")
            continue
        dfs.append(pd.read_csv(p))
        print(f"  [loaded ] {p}  ({len(dfs[-1])} rows)")
    if len(dfs) < 2:
        return
    targets = [
        ("naive", 1024), ("naive", 2048),
        ("tiled", 1024), ("tiled", 2048),
    ]
    print("\n  impl     N      mean(ms) across runs     std(ms)     CoV %")
    for impl, N in targets:
        means = []
        for d in dfs:
            row = d[(d["impl"] == impl) & (d["N"] == N)]
            if not row.empty:
                means.append(float(row["mean_ms"].iloc[0]))
        if not means:
            continue
        arr = np.array(means)
        mn = arr.mean()
        sd = arr.std(ddof=1) if arr.size > 1 else 0.0
        cov = 100.0 * sd / mn if mn > 0 else 0.0
        print(f"  {impl:8s} {N:5d}  {mn:18.4f}     {sd:9.4f}    {cov:6.2f}")


def main():
    if len(sys.argv) < 2:
        print("Usage: analyze_stats.py csv1 [csv2 ...]")
        sys.exit(1)
    paths = sys.argv[1:]
    primary = paths[0]
    if not os.path.exists(primary):
        print(f"CSV not found: {primary}")
        sys.exit(1)
    df = pd.read_csv(primary)
    print(f"== analyze_stats: primary CSV = {primary} ==")
    # Try to locate the matching raw-samples file (results.csv → samples.csv).
    samples_df = None
    cand = os.path.join(os.path.dirname(primary),
                        os.path.basename(primary).replace("results", "samples", 1))
    if cand != primary and os.path.exists(cand):
        samples_df = pd.read_csv(cand)
        print(f"   (samples: {cand}, {len(samples_df)} rows)")
    report_ci(df)
    report_slopes(df)
    report_outliers(df, samples_df)
    report_run3(paths)


if __name__ == "__main__":
    main()
