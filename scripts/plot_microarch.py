#!/usr/bin/env python3
"""Generate the out-of-scope micro-architecture charts from
results/results_microarch.csv (same schema as results.csv).

Usage:
    python scripts/plot_microarch.py [results/results_microarch.csv] [report/figs]

Charts produced:
    chartE1_gflops.png          GFLOPS grouped bars per N (reg/db/wmma/cublas)
    chartE2_precision_perf.png  GFLOPS vs max_rel_err_vs_fp64 (precision trade-off)
    chartE3_stream_overlap.png  seq vs 2-stream vs 4-stream end-to-end wall time
"""

import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Order + display labels for the kernels compared in chart E1/E2.
KERNELS = [
    ("baseline_tiled16", "baseline tiled16"),
    ("reg_tiled_64x64_4x4", "reg 64x64/4x4"),
    ("reg_tiled_128x128_8x8", "reg 128x128/8x8"),
    ("reg_tiled_db_64x64", "reg db 64x64"),
    ("wmma_tf32", "WMMA TF32"),
    ("wmma_fp16", "WMMA FP16"),
    ("cublas_fp32", "cuBLAS FP32"),
    ("cublas_tf32", "cuBLAS TF32"),
    ("cublas_fp16", "cuBLAS FP16"),
]

FALLBACK_PEAK_FP32 = 29800.0     # RTX 3080 FP32 peak (GFLOPS), reference line


def _by_label(df):
    """Index rows by (N, config_label) → first matching row."""
    return df.set_index(["N", "config_label"], drop=False)


def chartE1_gflops(df, out_dir):
    sizes = sorted(df["N"].unique())
    labels = [k for k, _ in KERNELS]
    disp = [d for _, d in KERNELS]
    idx = _by_label(df)

    fig, ax = plt.subplots(figsize=(12, 6))
    n_groups = len(labels)
    width = 0.8 / len(sizes)
    base_x = np.arange(n_groups)

    for si, N in enumerate(sizes):
        vals = []
        for lab in labels:
            try:
                vals.append(float(idx.loc[(N, lab), "gflops"]))
            except (KeyError, TypeError):
                vals.append(np.nan)
        ax.bar(base_x + si * width, vals, width=width, label=f"N={N}")

    ax.axhline(FALLBACK_PEAK_FP32, color="red", ls="--", lw=1,
               label=f"FP32 peak ≈ {FALLBACK_PEAK_FP32:.0f}")
    ax.set_xticks(base_x + 0.4 - width / 2)
    ax.set_xticklabels(disp, rotation=35, ha="right")
    ax.set_ylabel("GFLOPS")
    ax.set_yscale("log")
    ax.grid(True, axis="y", which="both", ls="--", alpha=0.4)
    ax.legend(ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "chartE1_gflops.png"), dpi=150)
    plt.close(fig)


def _precision_class(label):
    if "fp16" in label:
        return "FP16"
    if "tf32" in label:
        return "TF32"
    return "FP32"


def chartE2_precision_perf(df, out_dir):
    # Only rows with a genuine FP64 reference (N<=2048; at N=4096 the column is a
    # cross-check vs the FP32 baseline = exact match, not an FP64 error).
    sub = df[df["N"] <= 2048].copy()
    color = {"FP32": "#2563eb", "TF32": "#f97316", "FP16": "#dc2626"}
    # 'o' hand-written kernels, 's' cuBLAS
    seen = set()
    fig, ax = plt.subplots(figsize=(9, 6))
    for _, r in sub.iterrows():
        impl = r["impl"]
        if impl not in ("reg_tiling", "reg_baseline", "tensor_core", "cublas_ref"):
            continue
        try:
            err = float(r.get("max_rel_err_vs_fp64", np.nan))
        except (TypeError, ValueError):
            continue
        if not np.isfinite(err) or err <= 0:
            continue
        cls = _precision_class(str(r["config_label"]))
        is_cublas = (impl == "cublas_ref")
        marker = "s" if is_cublas else "o"
        src = "cuBLAS" if is_cublas else "hand"
        key = f"{cls} ({src})"
        ax.scatter(float(r["gflops"]), err, marker=marker, s=70, alpha=0.85,
                   color=color[cls], edgecolors="k", linewidths=0.4,
                   label=key if key not in seen else None)
        seen.add(key)

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("GFLOPS")
    ax.set_ylabel("max relative error vs FP64 reference")
    ax.grid(True, which="both", ls="--", alpha=0.4)
    ax.legend(title="precision (source)", ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "chartE2_precision_perf.png"), dpi=150)
    plt.close(fig)


def chartE3_stream_overlap(df, out_dir):
    df_s = df[df["impl"] == "stream_overlap"].copy()
    if df_s.empty:
        return
    sizes = sorted(df_s["N"].unique())
    variants = [("stream_seq", "sequential"), ("stream_2s", "2 streams"), ("stream_4s", "4 streams")]
    idx = _by_label(df_s)

    fig, ax = plt.subplots(figsize=(8, 5))
    width = 0.25
    base_x = np.arange(len(sizes))
    for vi, (lab, disp) in enumerate(variants):
        vals = []
        for N in sizes:
            try:
                vals.append(float(idx.loc[(N, lab), "mean_ms"]))
            except (KeyError, TypeError):
                vals.append(np.nan)
        bars = ax.bar(base_x + vi * width, vals, width=width, label=disp)
        ax.bar_label(bars, fmt="%.1f", fontsize=8)

    ax.set_xticks(base_x + width)
    ax.set_xticklabels([f"N={n}" for n in sizes])
    ax.set_ylabel("End-to-end wall time (ms)")
    ax.grid(True, axis="y", ls="--", alpha=0.4)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "chartE3_stream_overlap.png"), dpi=150)
    plt.close(fig)


def _box_by_config(ax, sub, configs, title, ylabel, logy=False):
    """Draw a box per config_label with GESD outliers (is_outlier=1) overlaid."""
    data, labels, positions = [], [], []
    out_x, out_y = [], []
    for i, (cfg, disp) in enumerate(configs):
        s = sub[sub["config_label"] == cfg]
        if s.empty:
            continue
        positions.append(len(labels))
        data.append(s["value"].values)
        labels.append(disp)
        o = s[s["is_outlier"] == 1]
        out_x.extend([positions[-1]] * len(o))
        out_y.extend(o["value"].values)
    if not data:
        return False
    bp = ax.boxplot(data, positions=positions, widths=0.6, showfliers=False,
                    patch_artist=True, manage_ticks=False)
    for box in bp["boxes"]:
        box.set(facecolor="#60a5fa", alpha=0.55)
    for med in bp["medians"]:
        med.set(color="black", linewidth=1.2)
    if out_x:
        ax.scatter(out_x, out_y, marker="x", color="red", s=45, zorder=5, label="GESD outlier")
    ax.set_xticks(positions)
    ax.set_xticklabels(labels, rotation=30, ha="right")
    if logy:
        ax.set_yscale("log")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, axis="y", which="both", ls="--", alpha=0.4)
    if out_x:
        ax.legend()
    return True


def chartE4_box_dist(samples, out_dir):
    """Kernel time_ms distribution (box) at N=2048 + stream-wall distribution."""
    df = samples[samples["metric"] == "time_ms"].copy()
    if df.empty:
        print("[chartE4] no time_ms samples; skipping")
        return

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    kern_cfgs = [(k, d) for k, d in KERNELS]
    target_N = 2048 if 2048 in set(df["N"].dropna().unique()) else \
        (sorted(df["N"].dropna().unique())[0] if not df["N"].dropna().empty else None)
    drew = False
    if target_N is not None:
        sub = df[(df["N"] == target_N) & (df["impl"] != "stream_overlap")]
        drew = _box_by_config(axes[0], sub, kern_cfgs,
                              f"Chart E4a: kernel time distribution (N={int(target_N)})",
                              "Kernel time (ms, log)", logy=True)
    if not drew:
        axes[0].set_visible(False)

    s_df = df[df["impl"] == "stream_overlap"]
    s_cfgs = [("stream_seq", "sequential"), ("stream_2s", "2 streams"), ("stream_4s", "4 streams")]
    sizes = sorted(s_df["N"].dropna().unique())
    if not s_df.empty and sizes:
        Ns = int(sizes[-1])
        sub = s_df[s_df["N"] == Ns]
        _box_by_config(axes[1], sub, s_cfgs,
                       f"Chart E4b: stream wall-time distribution (N={Ns})",
                       "End-to-end wall (ms)")
    else:
        axes[1].set_visible(False)

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "chartE4_box_dist.png"), dpi=150)
    plt.close(fig)


def main():
    csv_path = sys.argv[1] if len(sys.argv) > 1 else "results/results_microarch.csv"
    out_dir = sys.argv[2] if len(sys.argv) > 2 else "report/figs"
    os.makedirs(out_dir, exist_ok=True)

    df = pd.read_csv(csv_path)
    chartE1_gflops(df, out_dir)
    chartE2_precision_perf(df, out_dir)
    chartE3_stream_overlap(df, out_dir)

    # Distribution chart from raw samples (results_microarch → samples_microarch).
    samples_path = os.path.join(os.path.dirname(csv_path),
                                os.path.basename(csv_path).replace("results", "samples", 1))
    if os.path.exists(samples_path):
        samples = pd.read_csv(samples_path)
        samples["value"] = pd.to_numeric(samples["value"], errors="coerce")
        samples["is_outlier"] = pd.to_numeric(
            samples.get("is_outlier", 0), errors="coerce").fillna(0).astype(int)
        samples["N"] = pd.to_numeric(samples["N"], errors="coerce")
        chartE4_box_dist(samples, out_dir)
    else:
        print(f"[plot_microarch] no samples file at {samples_path}; skipping E4")
    print(f"Saved micro-arch charts to {out_dir}")


if __name__ == "__main__":
    main()
