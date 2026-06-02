#!/usr/bin/env python3
"""Distribution / outlier charts from raw per-run samples (results/samples.csv).

Usage:
    python scripts/plot_dist.py [results/results.csv] [results/samples.csv] [report/figs]

Charts produced:
    chart7_box_kernel.png    Kernel time_ms box-and-whisker per impl (serial/naive/tiled)
                             × N, with GESD-flagged outliers overlaid as red ×.
    chart8_box_transfer.png  H2D / D2H distribution, pageable vs pinned (15 reps).
    chart9_box_d2d_bw.png    D2D bandwidth (GB/s) distribution (box + jittered points).

Design note: the box/whiskers are drawn by matplotlib, but matplotlib's default
IQR fliers are turned OFF (showfliers=False). Outliers shown are exactly the ones
the C++ GESD test flagged (is_outlier=1), so the figure matches the CSV flags.
"""

import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def load_samples(path):
    """Load the long-format raw-sample CSV produced by SampleWriter."""
    df = pd.read_csv(path)
    # Defensive typing — value/is_outlier should be numeric.
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    df["is_outlier"] = pd.to_numeric(df.get("is_outlier", 0), errors="coerce").fillna(0).astype(int)
    df["N"] = pd.to_numeric(df["N"], errors="coerce")
    return df


# ---------------------------------------------------------------------------
def chart7_box_kernel(samples, out_dir):
    """Kernel time_ms distribution per impl × N with GESD outliers overlaid."""
    impls = [
        ("serial_ijk", "serial"),
        ("naive_default", "naive"),
        ("tiled_default", "tiled"),
    ]
    colors = {"serial": "#6b7280", "naive": "#2563eb", "tiled": "#10b981"}

    # Below N≈256 the kernel time sits at cudaEvent timer resolution (~µs), so
    # the distribution is quantised and GESD flags spuriously; restrict to the
    # regime where the timing is meaningful.
    MIN_N = 256
    df = samples[samples["metric"] == "time_ms"].copy()
    df = df[df["config_label"].isin([c for c, _ in impls])]
    df = df[df["N"] >= MIN_N]
    if df.empty:
        print("[chart7] no kernel time_ms samples; skipping")
        return

    sizes = sorted(df["N"].dropna().unique())
    n_impl = len(impls)
    group_w = 0.8
    box_w = group_w / n_impl

    # The reps are extremely repeatable: the inlier IQR is typically <1.5% of the
    # median (often 0% — quantised at timer resolution). Plotting absolute time on
    # the ~6-decade log axis needed to fit serial-vs-GPU made every box collapse
    # onto its median line. Since this section is about *run-to-run spread and
    # outliers* (absolute magnitudes are in the tables and Charts 1-5), we plot
    # each sample as a PERCENT DEVIATION from its own group median. Every box is
    # then centred at 0 and the axis only has to span the spread, so the box,
    # whiskers and outlier distance all become legible. A symlog y-axis keeps the
    # sub-percent boxes linear near 0 while still fitting the few GESD outliers
    # that sit tens of % out, all honestly in-scale.
    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(figsize=(13, 6))
    for ii, (cfg, disp) in enumerate(impls):
        positions, data, offset = [], [], (ii - (n_impl - 1) / 2.0) * box_w
        out_x, out_y, in_x, in_y = [], [], [], []
        for gi, N in enumerate(sizes):
            sub = df[(df["config_label"] == cfg) & (df["N"] == N)]
            if sub.empty:
                continue
            ref = np.median(sub["value"].values)          # group median = 0% line
            if ref <= 0:
                continue
            def pct(v):
                return 100.0 * (np.asarray(v, float) / ref - 1.0)
            pos = gi + offset
            positions.append(pos)
            data.append(pct(sub["value"].values))
            o = sub[sub["is_outlier"] == 1]
            out_x.extend([pos] * len(o))
            out_y.extend(pct(o["value"].values))
            inl = sub[sub["is_outlier"] != 1]
            jit = (rng.random(len(inl)) - 0.5) * box_w * 0.7
            in_x.extend(pos + jit)
            in_y.extend(pct(inl["value"].values))
        if not data:
            continue
        bp = ax.boxplot(data, positions=positions, widths=box_w * 0.9,
                        showfliers=False, patch_artist=True, manage_ticks=False)
        for box in bp["boxes"]:
            box.set(facecolor=colors[disp], alpha=0.45, edgecolor=colors[disp],
                    linewidth=1.4)
        for med in bp["medians"]:
            med.set(color="black", linewidth=1.6)
        for w in bp["whiskers"] + bp["caps"]:
            w.set(color=colors[disp], linewidth=1.2)
        # jittered raw samples so tight distributions remain visible
        if in_x:
            ax.scatter(in_x, in_y, s=10, color=colors[disp], alpha=0.55,
                       edgecolors="none", zorder=4)
        # one legend proxy per impl
        ax.plot([], [], color=colors[disp], lw=8, alpha=0.55, label=disp)
        if out_x:
            ax.scatter(out_x, out_y, marker="x", color="red", s=45, zorder=5,
                       label=None)
    # single red-x legend entry
    ax.scatter([], [], marker="x", color="red", s=45, label="GESD outlier")

    ax.axhline(0, color="black", lw=0.8, alpha=0.5)
    ax.set_yscale("symlog", linthresh=3, linscale=1.2)
    ax.set_xticks(range(len(sizes)))
    ax.set_xticklabels([str(int(n)) for n in sizes], rotation=30)
    ax.set_xlabel("Matrix size N")
    ax.set_ylabel("Kernel time: per-run deviation from group median (%)")
    ax.grid(True, axis="y", which="both", ls="--", alpha=0.4)
    ax.legend(ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "chart7_box_kernel.png"), dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
def chart8_box_transfer(samples, out_dir):
    """H2D / D2H distribution, pageable vs pinned (Phase C transfer_compare)."""
    df = samples[samples["config_label"].isin(
        ["tiled_pageable_transfer", "tiled_pinned_transfer"])].copy()
    df = df[df["metric"].isin(["h2d_ms", "d2h_ms"])]
    if df.empty:
        print("[chart8] no transfer samples; skipping")
        return

    sizes = sorted(df["N"].dropna().unique())
    series = [
        ("h2d_ms", "tiled_pageable_transfer", "H2D pageable", "#3b82f6"),
        ("h2d_ms", "tiled_pinned_transfer",  "H2D pinned",   "#1e3a8a"),
        ("d2h_ms", "tiled_pageable_transfer", "D2H pageable", "#f97316"),
        ("d2h_ms", "tiled_pinned_transfer",  "D2H pinned",   "#7c2d12"),
    ]
    n_s = len(series)
    group_w = 0.85
    box_w = group_w / n_s

    # Same story as chart7: transfer times are highly repeatable (IQR <1.5% of
    # the median) and the four series span a ~15x range, so on a shared absolute
    # axis the N=1024 group was crushed into the bottom ~20% and every box was a
    # flat line. We plot PERCENT DEVIATION from each group's median (boxes
    # centred at 0, spread legible) and print each group's absolute median (ms)
    # above its box so the magnitude story — pinned median lower than pageable —
    # is preserved. No GESD outliers occur here; the max deviation is ~2.5%, so a
    # plain linear axis suffices (no symlog needed, unlike chart7).
    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(figsize=(11, 6))
    label_y = 3.05  # ms-median annotation row, just above the box band
    for si, (metric, cfg, disp, col) in enumerate(series):
        positions, data, offset = [], [], (si - (n_s - 1) / 2.0) * box_w
        out_x, out_y, in_x, in_y = [], [], [], []
        for gi, N in enumerate(sizes):
            sub = df[(df["metric"] == metric) & (df["config_label"] == cfg) & (df["N"] == N)]
            if sub.empty:
                continue
            ref = np.median(sub["value"].values)          # group median = 0% line
            if ref <= 0:
                continue
            def pct(v):
                return 100.0 * (np.asarray(v, float) / ref - 1.0)
            pos = gi + offset
            positions.append(pos)
            data.append(pct(sub["value"].values))
            o = sub[sub["is_outlier"] == 1]
            out_x.extend([pos] * len(o))
            out_y.extend(pct(o["value"].values))
            inl = sub[sub["is_outlier"] != 1]
            jit = (rng.random(len(inl)) - 0.5) * box_w * 0.7
            in_x.extend(pos + jit)
            in_y.extend(pct(inl["value"].values))
            # absolute median (ms) printed above the box
            ax.text(pos, label_y, f"{ref:.3g}", rotation=90, ha="center",
                    va="bottom", fontsize=7.5, color=col)
        if not data:
            continue
        bp = ax.boxplot(data, positions=positions, widths=box_w * 0.9,
                        showfliers=False, patch_artist=True, manage_ticks=False)
        for box in bp["boxes"]:
            box.set(facecolor=col, alpha=0.45, edgecolor=col, linewidth=1.4)
        for med in bp["medians"]:
            med.set(color="black", linewidth=1.4)
        for w in bp["whiskers"] + bp["caps"]:
            w.set(color=col, linewidth=1.2)
        if in_x:
            ax.scatter(in_x, in_y, s=10, color=col, alpha=0.55,
                       edgecolors="none", zorder=4)
        ax.plot([], [], color=col, lw=8, alpha=0.6, label=disp)
        if out_x:
            ax.scatter(out_x, out_y, marker="x", color="red", s=40, zorder=5)
    ax.scatter([], [], marker="x", color="red", s=40, label="GESD outlier")

    ax.axhline(0, color="black", lw=0.8, alpha=0.5)
    ax.set_ylim(-3, 4.2)  # headroom for the ms-median labels above the boxes
    ax.set_xticks(range(len(sizes)))
    ax.set_xticklabels([str(int(n)) for n in sizes])
    ax.set_xlabel("Matrix size N  (numbers above boxes = absolute median, ms)")
    ax.set_ylabel("Transfer time: per-run deviation from group median (%)")
    ax.grid(True, axis="y", ls="--", alpha=0.4)
    ax.legend(ncol=3, fontsize=9, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "chart8_box_transfer.png"), dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
def chart9_box_d2d_bw(samples, out_dir):
    """D2D bandwidth (GB/s) per-copy distribution."""
    df = samples[samples["metric"] == "gbps"].copy()
    if df.empty:
        print("[chart9] no gbps samples; skipping")
        return

    vals = df["value"].values
    out = df[df["is_outlier"] == 1]["value"].values

    fig, ax = plt.subplots(figsize=(6, 6))
    bp = ax.boxplot([vals], positions=[1], widths=0.5, showfliers=False,
                    patch_artist=True, manage_ticks=False)
    for box in bp["boxes"]:
        box.set(facecolor="#8b5cf6", alpha=0.55)
    for med in bp["medians"]:
        med.set(color="black", linewidth=1.2)
    # jittered inlier points + red-x outliers
    jitter = 1.0 + (np.random.default_rng(0).random(len(vals)) - 0.5) * 0.25
    ax.scatter(jitter, vals, s=18, color="#4c1d95", alpha=0.6, zorder=3, label="per-copy")
    if len(out):
        ax.scatter([1.0] * len(out), out, marker="x", color="red", s=55,
                   zorder=5, label="GESD outlier")

    ax.set_xticks([1])
    ax.set_xticklabels(["D2D 256 MB"])
    ax.set_ylabel("Bandwidth (GB/s)")
    ax.grid(True, axis="y", ls="--", alpha=0.4)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "chart9_box_d2d_bw.png"), dpi=150)
    plt.close(fig)


def main():
    # results.csv arg is accepted for a consistent CLI but currently unused here.
    samples_path = sys.argv[2] if len(sys.argv) > 2 else "results/samples.csv"
    out_dir = sys.argv[3] if len(sys.argv) > 3 else "report/figs"
    os.makedirs(out_dir, exist_ok=True)

    samples = load_samples(samples_path)
    chart7_box_kernel(samples, out_dir)
    chart8_box_transfer(samples, out_dir)
    chart9_box_d2d_bw(samples, out_dir)
    print(f"Saved distribution charts to {out_dir}")


if __name__ == "__main__":
    main()
