"""Figures. Every function saves to <run_dir>/figures/ and shows inline inside Jupyter."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from .data import CLASS_NAMES


def _limits(all_xy):
    lo, hi = all_xy.min(axis=0), all_xy.max(axis=0)
    pad = np.maximum((hi - lo), 1e-4) * 0.06
    return lo, hi, pad


def plot_exploration(rt, start, paths, class_id=None, name=None):
    """One panel per method (same axes). Specialist: L1 vs L2; generalist: 2-D projection."""
    methods = [m for m in ("FAMO", "MGDA", "PCGrad") if m in paths]
    all_xy = np.vstack([np.array([p["xy"] for p in [start] + paths[m]]) for m in methods])
    lo, hi, pad = _limits(all_xy)
    fig, axes = plt.subplots(1, len(methods), figsize=(6 * len(methods), 5), sharex=True, sharey=True)
    axes = np.atleast_1d(axes)
    for ax, method in zip(axes, methods):
        xy = np.array([p["xy"] for p in [start] + paths[method]])
        ax.plot(xy[:, 0], xy[:, 1], "o-", label=method)
        ax.scatter(*start["xy"], marker="*", s=180, color="black", zorder=5, label="Awal")
        for epoch, pt in enumerate(xy):
            ax.annotate(
                "Awal" if epoch == 0 else f"E{epoch}", pt, xytext=(6, 6), textcoords="offset points", fontsize=9
            )
        ax.set(
            xlim=(lo[0] - pad[0], hi[0] + pad[0]),
            ylim=(lo[1] - pad[1], hi[1] + pad[1]),
            title=method,
            xlabel=f"Loss {CLASS_NAMES[class_id]}" if class_id is not None else "Rata-rata BCE hadir (10 kelas)",
        )
        ax.grid(alpha=0.3)
        ax.legend()
    if class_id is not None:
        axes[0].set_ylabel(f"Loss bukan {CLASS_NAMES[class_id]}")
        fig.suptitle(f"Exploration Specialist {class_id}: {CLASS_NAMES[class_id]}", fontsize=14)
    else:
        axes[0].set_ylabel("Rata-rata BCE tidak hadir (10 kelas)")
        fig.suptitle("Generalis — proyeksi 2D hasil exploration (bukan Pareto front 10D)")
    plt.tight_layout()
    rt.save_figure(
        fig, name or (f"specialist_{class_id:02d}_exploration" if class_id is not None else "generalist_exploration")
    )


def plot_expansion(rt, pool, pair, results, class_id=None, name=None):
    names = [n for n in results if n != "Tanpa expand"]
    if not names:
        return
    all_points = pool + [p for extra, _, _ in results.values() for p in extra]
    lo, hi, pad = _limits(np.array([p["xy"] for p in all_points]))
    fig, panels = plt.subplots(1, len(names), figsize=(5 * len(names), 5), sharex=True, sharey=True)
    panels = np.atleast_1d(panels)
    for ax, method in zip(panels, names):
        ax.scatter(*np.array([p["xy"] for p in pool]).T, color="silver", label="Exploration")
        if pair is not None:
            for label, point in zip(("A", "B"), pair):
                ax.scatter(*point["xy"], marker="s", zorder=3)
                ax.annotate(label, point["xy"])
        for r, point in enumerate(results[method][0], 1):
            ax.scatter(*point["xy"], color="darkgreen", zorder=4)
            note = (
                f"{r}: α={point['alpha_midpoint'][0]:.2f}"
                if class_id is not None and "alpha_midpoint" in point
                else str(r)
            )
            ax.annotate(note, point["xy"], xytext=(4, 5), textcoords="offset points")
        ax.set(
            title=f"{method} ({results[method][2]})",
            xlim=(lo[0] - pad[0], hi[0] + pad[0]),
            ylim=(lo[1] - pad[1], hi[1] + pad[1]),
            xlabel=f"Loss {CLASS_NAMES[class_id]}" if class_id is not None else "Rata-rata BCE hadir (10 kelas)",
        )
        ax.grid(alpha=0.3)
        ax.legend()
    if class_id is not None:
        panels[0].set_ylabel(f"Loss bukan {CLASS_NAMES[class_id]}")
        fig.suptitle(f"Expansion Specialist {class_id}: {CLASS_NAMES[class_id]}")
    else:
        panels[0].set_ylabel("Rata-rata BCE tidak hadir (10 kelas)")
        fig.suptitle("Generalis — proyeksi 2D hasil expansion (bukan Pareto front 10D)")
    plt.tight_layout()
    rt.save_figure(
        fig, name or (f"specialist_{class_id:02d}_expansion" if class_id is not None else "generalist_expansion")
    )


def plot_generalist_objectives(rt, paths):
    """The objectives actually optimised: 10 per-class validation BCEs at the last epoch."""
    methods = [m for m in ("FAMO", "MGDA", "PCGrad") if m in paths]
    fig, ax = plt.subplots(figsize=(13, 4))
    xx = np.arange(len(CLASS_NAMES))
    width = 0.23
    for shift, method in zip((-1, 0, 1), methods):
        ax.bar(xx + shift * width, paths[method][-1]["objectives"], width=width, label=f"{method} (akhir)")
    ax.set_xticks(xx, CLASS_NAMES, rotation=35, ha="right")
    ax.set(
        ylabel="BCE rata-rata dua logit per kelas", title="Generalis: 10 objektif validasi per kelas, epoch terakhir"
    )
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    plt.tight_layout()
    rt.save_figure(fig, "generalist_objectives_last_epoch")


def plot_pareto_quality(rt, pareto_rows, evaluator, paths):
    exp_rows = [r for r in pareto_rows if r["stage"] == "expansion"]
    if exp_rows:
        fig, ax = plt.subplots(figsize=(12, max(4, len(exp_rows) * 0.45)))
        ax.barh([r["method"] for r in exp_rows], [r["delta_hv"] for r in exp_rows])
        ax.set_xlabel("Delta HV validasi")
        ax.invert_yaxis()
        plt.tight_layout()
        rt.save_figure(fig, "generalist_delta_hv")
    fig, ax = plt.subplots(figsize=(7, 4))
    for method, ps in paths.items():
        ax.plot(
            range(1, len(ps) + 1),
            [evaluator.metrics(ps[:i])["hv"] for i in range(1, len(ps) + 1)],
            marker="o",
            label=method,
        )
    ax.set(xlabel="Epoch", ylabel="HV kumulatif validasi")
    ax.legend()
    plt.tight_layout()
    rt.save_figure(fig, "generalist_hv_per_epoch")


def plot_refinement_heads(rt, source_losses, refinements):
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(CLASS_NAMES, source_losses, "o-", label="Source")
    for name, r in refinements.items():
        if r["best"] is not None:
            ax.plot(CLASS_NAMES, r["best"]["objectives"], "o-", label=name)
    ax.tick_params(axis="x", rotation=35)
    ax.set_ylabel("BCE validasi per head")
    ax.legend(fontsize=7)
    plt.tight_layout()
    rt.save_figure(fig, "generalist_refinement_per_head")


def plot_generalist_winner(rt, winner, comparison):
    fig, axes = plt.subplots(1, 2, figsize=(17, 5))
    axes[0].bar(np.arange(len(CLASS_NAMES)), winner["objectives"])
    axes[0].set_xticks(np.arange(len(CLASS_NAMES)), CLASS_NAMES, rotation=35, ha="right")
    axes[0].set(title=f"Generalist terpilih: {winner['name']}", ylabel="BCE validasi per kelas")
    axes[0].grid(axis="y", alpha=0.3)
    shown = [r for r in comparison if r["status"] == "ok"]
    axes[1].barh([r["method"] for r in shown], [r["test_f1_macro"] for r in shown])
    axes[1].invert_yaxis()
    axes[1].set(xlim=(0, 1), xlabel="F1 macro TEST", title="Perbandingan generalist per metode")
    axes[1].grid(axis="x", alpha=0.3)
    plt.tight_layout()
    rt.save_figure(fig, "generalist_winner")
