from __future__ import annotations

import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from model import FIGURE_DIR, OUTPUT_DIR, load_input

SOLUTION_ALPHA_PATTERN = re.compile(r"^solution_(?P<alpha>.+)\.json$")

RUNTIME_PANELS: list[tuple[tuple[float, float], list[str]]] = [
    ((0.02, 0.055), ["uniform", "proportional_accuracy"]),
    ((2.0, 11.5), ["best_single", "greedy_ratio"]),
    ((635.0, 750.0), ["proposed"]),
    ((8200.0, 11000.0), ["marginal_efficiency"]),
]

RUNTIME_PANEL_XTICKS: list[list[float]] = [
    [0.02, 0.03, 0.04, 0.05],
    [2, 4, 6, 8, 10],
    [640, 680, 720],
    [8500, 9500, 10500],
]

METHOD_LABELS: dict[str, str] = {
    "proposed": "Proposed",
    "best_single": "Best single",
    "marginal_efficiency": "Marginal",
    "greedy_ratio": "Greedy",
    "uniform": "Uniform",
    "proportional_accuracy": "Proportional",
}

METHOD_COLORS: dict[str, str] = {
    "proposed": "#C44E52",
    "best_single": "#4C72B0",
    "marginal_efficiency": "#55A868",
    "greedy_ratio": "#8172B3",
    "uniform": "#CCB974",
    "proportional_accuracy": "#64B5CD",
}


def _load_methods(path: Path) -> list[dict]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Run `python runner.py` first.")
    return json.loads(path.read_text(encoding="utf-8"))


def _load_alpha_results() -> list[tuple[float, list[dict]]]:
    alpha_files: list[tuple[float, Path]] = []
    for path in OUTPUT_DIR.glob("solution_*.json"):
        match = SOLUTION_ALPHA_PATTERN.match(path.name)
        if match is None:
            continue
        alpha_files.append((float(match.group("alpha")), path))

    alpha_files.sort(key=lambda item: item[0])
    print([alpha for alpha, _ in alpha_files])
    return [(alpha, _load_methods(path)) for alpha, path in alpha_files]


def _method_names(alpha_results: list[tuple[float, list[dict]]]) -> list[str]:
    names: list[str] = []
    seen: set[str] = set()
    for _, methods in alpha_results:
        for method in methods:
            name = method["name"]
            if name not in seen:
                names.append(name)
                seen.add(name)
    return names


def plot_fnr_comparison(alpha_results: list[tuple[float, list[dict]]], out_dir: Path):
    plt.rcParams.update({
        "axes.labelsize": 21,  
        "figure.labelsize": 21,
        "xtick.labelsize": 19,
        "ytick.labelsize": 19,
        "legend.fontsize": 20
    })
    method_names = _method_names(alpha_results)
    alphas = [alpha for alpha, _ in alpha_results]
    n_alphas = len(alphas)
    n_methods = len(method_names)

    group_width = 0.72
    group_gap = 0.28
    bar_width = group_width / n_methods
    x_centers = np.arange(n_alphas) * (group_width + group_gap)

    fig, ax = plt.subplots(figsize=(10, 6))
    for idx, name in enumerate(method_names):
        fnrs = []
        for _, methods in alpha_results:
            method = next(m for m in methods if m["name"] == name)
            fnrs.append(max(method["exact_fnr"], 1e-12))
        offset = (idx - (n_methods - 1) / 2) * bar_width
        ax.bar(
            x_centers + offset,
            fnrs,
            bar_width,
            label=METHOD_LABELS[name],
            color=METHOD_COLORS[name],
            edgecolor="white",
            linewidth=0.6,
        )

    ax.set_xticks(x_centers)
    ax.set_xticklabels([f"{alpha:g}" for alpha in alphas])
    ax.set_xlabel(r"$\alpha$")
    ax.set_ylabel("FNR (log scale)")
    ax.set_yscale("log")
    ax.set_ylim(2 * 1e-8, 2)
    ax.grid(True, alpha=0.3, axis="x", which="both")
    ax.legend(loc="upper center", ncol= 3)
    ax.set_xlim(x_centers[0] - group_width, x_centers[-1] + group_width)

    fig.tight_layout()
    fig.savefig(out_dir / "fnr_comparison.pdf", dpi= 300, format="pdf")
    plt.close(fig)


def _draw_runtime_panel_boxplot(
    ax: plt.Axes,
    panel_methods: list[str],
    runtimes_ms: list[list[float]],
    method_names: list[str],
    x_lo: float,
    x_hi: float,
) -> None:
    panel_data: list[list[float]] = []
    panel_colors: list[str] = []
    for name in panel_methods:
        idx = method_names.index(name)
        panel_data.append([t for t in runtimes_ms[idx] if x_lo <= t <= x_hi])
        panel_colors.append(METHOD_COLORS[name])

    positions = np.arange(len(panel_data))
    box = ax.boxplot(
        panel_data,
        positions=positions,
        widths=0.55,
        vert=False,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": "black", "linewidth": 1.2},
    )
    for patch, color in zip(box["boxes"], panel_colors):
        patch.set_facecolor(color)
        patch.set_edgecolor("black")
    ax.set_yticks(positions)
    ax.set_yticklabels([METHOD_LABELS[name] for name in panel_methods], ha="right")


def plot_runtime_comparison(alpha_results: list[tuple[float, list[dict]]], out_dir: Path):
    plt.rcParams.update({
        "axes.labelsize": 21,
        "figure.labelsize": 21,
        "xtick.labelsize": 19,
        "ytick.labelsize": 19,
        "legend.fontsize": 20
    })

    method_names = _method_names(alpha_results)
    runtimes_ms = []
    for name in method_names:
        times = []
        for _, methods in alpha_results:
            method = next(m for m in methods if m["name"] == name)
            times.append(method["runtime_sec"] * 1000.0)
        runtimes_ms.append(times)

    height_ratios = [len(panel_methods) for _, panel_methods in RUNTIME_PANELS]
    fig, axes = plt.subplots(
        len(RUNTIME_PANELS),
        1,
        figsize=(10, 6),
        gridspec_kw={"height_ratios": height_ratios, "hspace": 0.38},
    )
    axes = np.atleast_1d(axes).ravel()

    for ax, ((x_lo, x_hi), panel_methods), xticks in zip(
        axes, RUNTIME_PANELS, RUNTIME_PANEL_XTICKS
    ):
        ax.set_xlim(x_lo, x_hi)
        _draw_runtime_panel_boxplot(
            ax, panel_methods, runtimes_ms, method_names, x_lo, x_hi
        )
        ax.set_ylim(-0.5, len(panel_methods) - 0.5)
        ax.invert_yaxis()
        ax.set_xticks(xticks)
        ax.grid(True, alpha=0.5, linewidth=1.5, linestyle="--")

    fig.supxlabel("Runtime (ms)")
    fig.supylabel("Method")
    fig.subplots_adjust(right=0.97, top=0.98, left=0.20, bottom=0.12)
    fig.savefig(out_dir / "runtime_comparison.pdf", dpi= 300, format="pdf")
    plt.close(fig)


def plot_all(alpha_results: list[tuple[float, list[dict]]], out_dir: Path):
    out_dir.mkdir(exist_ok=True)
    plot_fnr_comparison(alpha_results, out_dir)
    plot_runtime_comparison(alpha_results, out_dir)
    for path in [out_dir / "fnr_comparison.pdf",out_dir / "runtime_comparison.pdf"]:
        print(f"Wrote {path}")


def run_plots(out_dir: Path = FIGURE_DIR) -> list[Path]:
    out_dir.mkdir(exist_ok=True)
    alpha_results = _load_alpha_results()
    plot_all(alpha_results, out_dir)


if __name__ == "__main__":
    run_plots()
