from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from approx_sample import COMPARISON_CACHE
from model import FIGURE_DIR


def rel_err(exact: np.ndarray, approx: np.ndarray) -> np.ndarray:
    denom = np.maximum(exact, approx)
    return np.abs(approx - exact) / np.maximum(denom, 1e-16)


def load_comparison_cache() -> dict[str, np.ndarray]:
    """Load FNR arrays written by :func:`save_comparison_cache`."""
    with np.load(COMPARISON_CACHE) as z:
        return {
            key: z[key] for key in ["exact", "normal", "edgeworth", "saddle"]
        }

def plot_comparison(bundle: dict[str, np.ndarray]):
    """Draw comparison figures from a precomputed bundle."""
    FIGURE_DIR.mkdir(exist_ok=True)

    exact = bundle["exact"]


    plt.rcParams.update({
        "axes.labelsize": 21,
        "xtick.labelsize": 19,
        "ytick.labelsize": 19, 
        "legend.fontsize": 20
    })

    LABELS = {
        "normal": "Normal",
        "edgeworth": "Edgeworth",
        "saddle": "Saddle"
    }

    MARKERS = {
        "normal": "o",
        "edgeworth": "^",
        "saddle": "s"
    }

    METHOD_COLORS = {
        "normal": "orange",
        "edgeworth": "green",
        "saddle": "purple"
    }

    KEYS = ["normal", "edgeworth", "saddle"]

    eps = 1e-16

    fig, ax = plt.subplots(figsize=(6, 5))
    for label in KEYS:
        ax.scatter(np.log10(exact + eps), rel_err(exact, bundle[label]), s= 60, label=LABELS[label], marker=MARKERS[label], color=METHOD_COLORS[label])
    ax.set_xlabel(r"$\log_{10}$ exact FNR")
    ax.set_ylabel(r"Relative error")
    ax.set_ylim(-0.05, 1.6)
    ax.legend(loc="upper center",ncol=2,columnspacing=0.15)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "approx_scatter.pdf", dpi=300, format="pdf")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6,5))
    min_log = np.log10(max(exact[exact > 0].min(), 1e-20) + eps)
    max_log = np.log10(max(exact[exact > 0].max(), 1e-20) + eps)
    ax.plot([min_log, max_log], [min_log, max_log], "k--", lw= 2, label="Ideal line")
    for key in KEYS:
        ax.scatter(np.log10(exact + eps), np.log10(bundle[key] + eps), s= 60, label=LABELS[key], marker=MARKERS[key], color=METHOD_COLORS[key])
    ax.set_ylim(-6.6, -0.4)
    ax.set_xlabel(r"$\log_{10}$ exact FNR")
    ax.set_ylabel(r"$\log_{10}$ approximate FNR")
    ax.legend(loc="upper center", ncol=2, columnspacing=0.15)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "approx_scatter_log.pdf", dpi=300, format="pdf")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 5))
    bp = ax.boxplot(
        [rel_err(exact, bundle[key]) for key in KEYS],
        tick_labels=[LABELS[key] for key in KEYS],
        patch_artist=True,
    )
    for patch, color in zip(bp["boxes"], [METHOD_COLORS[key] for key in KEYS]):
        patch.set_facecolor(color)
        patch.set_alpha(0.55)
    ax.set_ylabel(r"Relative error")
    ax.set_xlabel("Approx method")
    ax.set_yscale("log")
    ax.grid(True, alpha=0.5, linewidth= 1.5)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "approx_error_boxplot.pdf", dpi=300, format="pdf")
    plt.close(fig)


def run_plots():
    bundle = load_comparison_cache()
    print(f"Loaded {len(bundle['exact'])} samples from {COMPARISON_CACHE}")
    plot_comparison(bundle)


if __name__ == "__main__":
    run_plots()
