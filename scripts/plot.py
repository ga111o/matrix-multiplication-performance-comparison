#!/usr/bin/env python3
"""Generate report charts from results/results.csv (v2 schema).

Usage:
    python scripts/plot.py [results/results.csv] [report/figs]

Charts produced:
    chart1_time_vs_N.png        Time vs N (log-log) with regression slope
    chart2_gflops.png           GFLOPS bar (Naive vs Tiled) + theoretical peak
    chart3_speedup.png          Speedup ratios (Serial/Naive, Serial/Tiled, Naive/Tiled)
    chart4_heatmap.png          Naive block heatmap (N=1024, x=block_x, y=block_y)
    chart5_roofline.png         AI vs GFLOPS roofline using measured D2D BW
    chart6_transfer_stack.png   Stacked transfer cost (H2D / kernel / D2H) pageable vs pinned
"""

import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# RTX 3080 reference numbers (used only as fallback when CSV doesn't supply BW).
# Approx FP32 peak ~ 29.8 TFLOPS, BW ~ 760 GB/s; values shown as dashed reference.
FALLBACK_PEAK_GFLOPS = 29800.0
FALLBACK_BW_GBS      = 760.0


def fit_loglog_slope(xs, ys):
    """Linear regression in log-log space; returns (slope, intercept)."""
    xs = np.asarray(xs, dtype=float)
    ys = np.asarray(ys, dtype=float)
    mask = (xs > 0) & (ys > 0) & np.isfinite(ys)
    if mask.sum() < 2:
        return float("nan"), float("nan")
    lx = np.log(xs[mask])
    ly = np.log(ys[mask])
    slope, intercept = np.polyfit(lx, ly, 1)
    return slope, intercept


def chart1_time_vs_N(df_main, out_dir):
    fig, ax = plt.subplots(figsize=(8, 5))
    slopes = {}
    for impl in ["serial", "naive", "tiled"]:
        sub = df_main[df_main["impl"] == impl].sort_values("N")
        if sub.empty:
            continue
        yerr = sub["std_ms"].values if "std_ms" in sub.columns else None
        ax.errorbar(sub["N"], sub["mean_ms"], yerr=yerr, marker="o", capsize=3,
                    elinewidth=1, label=impl)
        slope, _ = fit_loglog_slope(sub["N"].values, sub["mean_ms"].values)
        slopes[impl] = slope
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Matrix size N")
    ax.set_ylabel("Mean kernel time (ms)")
    ax.grid(True, which="both", ls="--", alpha=0.4)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "chart1_time_vs_N.png"), dpi=150)
    plt.close(fig)


def chart2_gflops(df_main, out_dir, peak_gflops=FALLBACK_PEAK_GFLOPS):
    sizes = sorted(df_main["N"].unique())
    fig, ax = plt.subplots(figsize=(10, 5))
    width = 0.35
    xs = np.arange(len(sizes))
    # GFLOPS = const / time, so its relative error ≈ relative error of the
    # kernel time (std_ms / mean_ms). Propagate that to a GFLOPS error bar.
    def gf_with_err(n, impl):
        rows = df_main[(df_main.N == n) & (df_main.impl == impl)]
        if rows.empty:
            return float("nan"), 0.0
        gf = float(rows["gflops"].mean())
        mean_ms = float(rows["mean_ms"].mean())
        std_ms = float(rows["std_ms"].mean()) if "std_ms" in rows.columns else 0.0
        err = gf * (std_ms / mean_ms) if mean_ms > 0 else 0.0
        return gf, err

    naive_gf, naive_err, tiled_gf, tiled_err = [], [], [], []
    for n in sizes:
        g, e = gf_with_err(n, "naive"); naive_gf.append(g); naive_err.append(e)
        g, e = gf_with_err(n, "tiled"); tiled_gf.append(g); tiled_err.append(e)
    ax.bar(xs - width / 2, naive_gf, width=width, yerr=naive_err, capsize=3, label="Naive")
    ax.bar(xs + width / 2, tiled_gf, width=width, yerr=tiled_err, capsize=3, label="Tiled")
    ax.axhline(peak_gflops, color="red", ls="--", lw=1, label=f"Theoretical peak ≈ {peak_gflops:.0f}")
    ax.set_xticks(xs)
    ax.set_xticklabels([str(n) for n in sizes], rotation=30)
    ax.set_xlabel("Matrix size N")
    ax.set_ylabel("GFLOPS")
    ax.set_yscale("log")
    ax.grid(True, axis="y", which="both", ls="--", alpha=0.4)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "chart2_gflops.png"), dpi=150)
    plt.close(fig)


def chart3_speedup(df_main, out_dir):
    sizes = sorted(df_main["N"].unique())
    sp_sn, sp_st, sp_nt = [], [], []
    xs = []
    for n in sizes:
        s_rows = df_main[(df_main.N == n) & (df_main.impl == "serial")]
        n_rows = df_main[(df_main.N == n) & (df_main.impl == "naive")]
        t_rows = df_main[(df_main.N == n) & (df_main.impl == "tiled")]
        if s_rows.empty or n_rows.empty or t_rows.empty:
            # Skip N where any leg is missing (e.g., N=4096 has no serial).
            n_ms = n_rows["mean_ms"].mean() if not n_rows.empty else float("nan")
            t_ms = t_rows["mean_ms"].mean() if not t_rows.empty else float("nan")
            if not n_rows.empty and not t_rows.empty:
                xs.append(n)
                sp_sn.append(float("nan"))
                sp_st.append(float("nan"))
                sp_nt.append(n_ms / t_ms if t_ms > 0 else 0)
            continue
        s_ms = s_rows["mean_ms"].mean()
        n_ms = n_rows["mean_ms"].mean()
        t_ms = t_rows["mean_ms"].mean()
        xs.append(n)
        sp_sn.append(s_ms / n_ms if n_ms > 0 else 0)
        sp_st.append(s_ms / t_ms if t_ms > 0 else 0)
        sp_nt.append(n_ms / t_ms if t_ms > 0 else 0)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(xs, sp_sn, marker="o", label="Serial / Naive")
    ax.plot(xs, sp_st, marker="s", label="Serial / Tiled")
    ax.plot(xs, sp_nt, marker="^", label="Naive / Tiled")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Matrix size N")
    ax.set_ylabel("Speedup")
    ax.grid(True, which="both", ls="--", alpha=0.4)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "chart3_speedup.png"), dpi=150)
    plt.close(fig)


def chart4_heatmap(df, out_dir):
    """Naive block-config heatmap at N=1024."""
    df_ns = df[(df["impl"] == "naive_sens") & (df["N"] == 1024)].copy()
    if df_ns.empty:
        return
    bx_vals = sorted(df_ns["block_x"].unique())
    by_vals = sorted(df_ns["block_y"].unique())
    Z = np.full((len(by_vals), len(bx_vals)), np.nan)
    for _, r in df_ns.iterrows():
        i = by_vals.index(int(r.block_y))
        j = bx_vals.index(int(r.block_x))
        Z[i, j] = float(r.gflops)

    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(Z, origin="lower", aspect="auto", cmap="viridis")
    ax.set_xticks(range(len(bx_vals)))
    ax.set_xticklabels([str(v) for v in bx_vals])
    ax.set_yticks(range(len(by_vals)))
    ax.set_yticklabels([str(v) for v in by_vals])
    ax.set_xlabel("block_x")
    ax.set_ylabel("block_y")
    # annotate cells
    for i in range(Z.shape[0]):
        for j in range(Z.shape[1]):
            v = Z[i, j]
            if not np.isnan(v):
                ax.text(j, i, f"{v:.0f}", ha="center", va="center",
                        color="white" if v < np.nanmean(Z) else "black", fontsize=8)
    fig.colorbar(im, ax=ax, label="GFLOPS")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "chart4_heatmap.png"), dpi=150)
    plt.close(fig)


def chart5_roofline(df, out_dir, peak_gflops=FALLBACK_PEAK_GFLOPS):
    # Pull measured D2D bandwidth if a bw_d2d row exists.
    bw_row = df[df["impl"] == "bw_d2d"]
    bw_gbs = float(bw_row["gflops"].iloc[0]) if not bw_row.empty else FALLBACK_BW_GBS

    # Naive AI ≈ 0.25 FLOP/byte; Tiled AI ≈ TILE/4 (per element-load).
    ai_axis = np.logspace(-2, 3, 200)
    roof_mem = bw_gbs * ai_axis        # GB/s × FLOP/byte = GFLOPS
    roof = np.minimum(peak_gflops, roof_mem)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(ai_axis, roof, lw=2, label=f"Roofline (BW={bw_gbs:.0f} GB/s, peak={peak_gflops:.0f} GFLOPS)")
    ax.axhline(peak_gflops, ls="--", color="red", alpha=0.5)

    # Scatter measured Naive/Tiled across the available sizes.
    df_main = df[df["impl"].isin(["naive", "tiled"])]
    for impl, marker, ai_calc in [("naive", "o", lambda row: 0.25),
                                  ("tiled", "s", lambda row: max(1, int(row.get("tile") or 16)) / 4.0)]:
        sub = df_main[df_main["impl"] == impl]
        xs, ys, labels = [], [], []
        for _, r in sub.iterrows():
            ai = ai_calc(r)
            xs.append(ai); ys.append(float(r["gflops"])); labels.append(int(r["N"]))
        if xs:
            ax.scatter(xs, ys, marker=marker, label=impl)
            for x, y, lab in zip(xs, ys, labels):
                ax.annotate(str(lab), (x, y), fontsize=7, alpha=0.7)

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Arithmetic Intensity (FLOP/byte)")
    ax.set_ylabel("GFLOPS")
    ax.grid(True, which="both", ls="--", alpha=0.4)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "chart5_roofline.png"), dpi=150)
    plt.close(fig)


def chart6_transfer_stack(df, out_dir):
    """Stacked bar: H2D / kernel / D2H for pageable vs pinned, per N.

    The absolute times span ~2 orders of magnitude across N, so a single shared
    linear y-axis lets the largest N (e.g. 2048) flatten the small-N stacks into
    invisible slivers. We instead draw one small-multiple subplot per N, each
    with its own auto-scaled y-axis, so every N's pageable-vs-pinned composition
    is clearly readable while the per-N absolute scale is annotated on the axis.
    """
    df_t = df[df["impl"] == "transfer_compare"].copy()
    if df_t.empty:
        return
    sizes = sorted(df_t["N"].unique())
    modes = ["pageable", "pinned"]

    fig, axes = plt.subplots(
        1, len(sizes), figsize=(2.6 * len(sizes) + 1.0, 5), squeeze=False
    )
    axes = axes[0]

    for ax, n in zip(axes, sizes):
        bar_x, h2d, kernel, d2h, kstd = [], [], [], [], []
        for m in modes:
            sub = df_t[(df_t.N == n) & (df_t.host_alloc_mode == m)]
            if sub.empty:
                continue
            bar_x.append(m)
            # h2d_ms / d2h_ms are 15-rep means; mean_ms is the kernel mean.
            h2d.append(float(sub["h2d_ms"].iloc[0]))
            kernel.append(float(sub["mean_ms"].iloc[0]))
            d2h.append(float(sub["d2h_ms"].iloc[0]))
            kstd.append(float(sub["std_ms"].iloc[0]) if "std_ms" in sub.columns else 0.0)

        xs = np.arange(len(bar_x))
        h2d, kernel, d2h, kstd = map(np.array, (h2d, kernel, d2h, kstd))
        ax.bar(xs, h2d,    width=0.6, label="H2D",          color="#3b82f6")
        ax.bar(xs, kernel, width=0.6, bottom=h2d,           label="Tiled kernel", color="#10b981")
        ax.bar(xs, d2h,    width=0.6, bottom=h2d + kernel,  label="D2H",          color="#f97316")
        totals = h2d + kernel + d2h
        ax.errorbar(xs, totals, yerr=kstd, fmt="none", ecolor="black",
                    capsize=3, elinewidth=1, label="kernel ± std")
        ax.set_xticks(xs)
        ax.set_xticklabels(bar_x)
        ax.set_xlim(-0.6, len(bar_x) - 0.4)
        ax.set_title(f"N={n}")
        ax.grid(True, axis="y", ls="--", alpha=0.4)
        ax.margins(y=0.12)

    axes[0].set_ylabel("Time (ms)")
    # single shared legend (handles are identical across subplots)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4,
               bbox_to_anchor=(0.5, 1.02), frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "chart6_transfer_stack.png"),
                dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    csv_path = sys.argv[1] if len(sys.argv) > 1 else "results/results.csv"
    out_dir = sys.argv[2] if len(sys.argv) > 2 else "report/figs"
    os.makedirs(out_dir, exist_ok=True)

    df = pd.read_csv(csv_path)
    df_main = df[df["impl"].isin(["serial", "naive", "tiled"])].copy()

    chart1_time_vs_N(df_main, out_dir)
    chart2_gflops(df_main, out_dir)
    chart3_speedup(df_main, out_dir)
    chart4_heatmap(df, out_dir)
    chart5_roofline(df, out_dir)
    chart6_transfer_stack(df, out_dir)

    # Backwards-compatible sensitivity panel (kept for v1-style sensitivity figure).
    df_ns = df[df["impl"] == "naive_sens"].copy()
    df_ts = df[df["impl"] == "tiled_sens"].copy()
    if not df_ns.empty and not df_ts.empty:
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        for n in sorted(df_ns["N"].unique()):
            sub = df_ns[df_ns["N"] == n].sort_values(["block_x", "block_y"])
            labels = [f"{int(r.block_x)}x{int(r.block_y)}" for _, r in sub.iterrows()]
            axes[0].plot(labels, sub["gflops"], marker="o", label=f"N={n}")
        axes[0].set_title("Naive block sensitivity")
        axes[0].set_xlabel("Block size")
        axes[0].set_ylabel("GFLOPS")
        axes[0].grid(True, ls="--", alpha=0.4)
        axes[0].tick_params(axis="x", rotation=45)
        axes[0].legend()

        for n in sorted(df_ts["N"].unique()):
            sub = df_ts[df_ts["N"] == n].sort_values("tile")
            labels = [f"T={int(r.tile)}" for _, r in sub.iterrows()]
            axes[1].plot(labels, sub["gflops"], marker="s", label=f"N={n}")
        axes[1].set_title("Tiled tile sensitivity")
        axes[1].set_xlabel("Tile size")
        axes[1].set_ylabel("GFLOPS")
        axes[1].grid(True, ls="--", alpha=0.4)
        axes[1].legend()

        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "chart4_sensitivity.png"), dpi=150)
        plt.close(fig)

    print(f"Saved charts to {out_dir}")


if __name__ == "__main__":
    main()
