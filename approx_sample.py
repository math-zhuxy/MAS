"""
Sample decisions and evaluate exact / approximate FNR for diagnostics.

Writes ``output/approx_comparison.npz``. Does not draw figures — use ``approx_plot.py``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from approx import (
    approx_edgeworth,
    approx_normal,
    approx_saddlepoint,
)
from objective import objective_func
from model import OUTPUT_DIR, load_input

COMPARISON_CACHE = OUTPUT_DIR / "approx_comparison.npz"
DEFAULT_X_MAX = 200


def _clip_x(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=int).reshape(-1)
    return np.clip(x, 0, DEFAULT_X_MAX)

def _scale_seed(x: np.ndarray, factor: float) -> np.ndarray:
    return _clip_x(np.round(np.asarray(x, dtype=float) * factor))

def _collect_solution_seeds() -> list[np.ndarray]:
    """Seeds from ``solution.json`` (excluding ``best_single``), scaled for tail exploration."""
    seeds: list[np.ndarray] = []

    sol_path = OUTPUT_DIR / "solution.json"

    with open(sol_path, encoding="utf-8") as f:
        methods = json.load(f)
    for method in methods:
        if method.get("name") == "best_single" or "x" not in method:
            continue
        base = np.asarray(method["x"], dtype=float)
        for factor in (1.0, 2.0, 5.0, 10.0):
            seeds.append(_scale_seed(base, factor))

    return seeds


def _random_neighbor(
    x: np.ndarray,
    rng: np.random.Generator
) -> np.ndarray:
    """± copies on one agent, or transfer between two (no budget check)."""
    x = _clip_x(x)
    n = len(x)
    i = int(rng.integers(0, n))
    if rng.random() < 0.35 and x[i] > 0:
        x[i] -= 1
        return x
    step = int(rng.integers(1, max(2, DEFAULT_X_MAX // 20 + 1)))
    x[i] = min(DEFAULT_X_MAX, x[i] + step)
    if rng.random() < 0.25:
        j = int(rng.integers(0, n))
        if j != i and x[j] > 0:
            shift = int(rng.integers(1, min(x[j], step) + 1))
            x[j] -= shift
            x[i] = min(DEFAULT_X_MAX, x[i] + shift)
    return x


def _sample_from_seeds(
    rng: np.random.Generator,
    seeds: list[np.ndarray]
) -> np.ndarray:
    """Perturb a solution seed or the current best tail point."""
    x = seeds[int(rng.integers(0, len(seeds)))].copy()
    for _ in range(int(rng.integers(1, 6))):
        x = _random_neighbor(x, rng)
    return x


def sample_decisions(
    n_attempts: int,
    rng: np.random.Generator
) -> list[np.ndarray]:
    """
    Collect tail-region decisions from ``solution.json`` seeds (no budget).

    Seeds exclude ``best_single``; exploration is local perturbation only.
    """
    seen: set[tuple[int, ...]] = set()
    samples: list[np.ndarray] = []

    def _accept(x: np.ndarray) -> bool:
        x = _clip_x(x)
        key = tuple(int(v) for v in x)
        if key in seen:
            return False
        seen.add(key)
        samples.append(x)
        return True

    seeds = _collect_solution_seeds()

    for x in seeds:
        _accept(x)

    attempts = 0
    while attempts < n_attempts:
        attempts += 1
        x = _sample_from_seeds(rng, seeds)
        _accept(x)
    return samples


def compute_comparison_data(
    n_attempts: int,
    seed: int,
    data: dict
) -> dict[str, np.ndarray]:
    """Sample decisions and evaluate exact / approximate FNR."""
    rng = np.random.default_rng(seed)
    decisions = sample_decisions(
        n_attempts,
        rng
    )

    exact = np.array([objective_func(x, data) for x in decisions])
    normal = np.array([approx_normal(x, data) for x in decisions])
    edgeworth = np.array([approx_edgeworth(x, data) for x in decisions])
    saddle = np.array([approx_saddlepoint(x, data) for x in decisions])

    return {
        "exact": exact,
        "normal": normal,
        "edgeworth": edgeworth,
        "saddle": saddle,
    }


def save_comparison_cache(bundle: dict[str, np.ndarray | int | float], path: Path | None = None) -> Path:
    """Persist comparison arrays to ``output/approx_comparison.npz``."""
    path = path or COMPARISON_CACHE
    path.parent.mkdir(exist_ok=True)
    np.savez(
        path,
        exact=bundle["exact"],
        normal=bundle["normal"],
        edgeworth=bundle["edgeworth"],
        saddle=bundle["saddle"],
    )
    print(f"Saved comparison data to {path}")
    return path


def run_sampling(
    n_attempts: int,
    seed: int,
    cache_path: Path,
) -> dict[str, np.ndarray | int | float]:
    """Sample, evaluate, and write ``approx_comparison.npz``."""
    data = load_input()
    bundle = compute_comparison_data(
        n_attempts,
        seed,
        data
    )
    save_comparison_cache(bundle, cache_path)

    print(f"Unique samples: {len(bundle['exact'])} (no budget, max_x={DEFAULT_X_MAX})")
    print(f"Exact FNR range: [{np.min(bundle['exact']):.4e}, {np.max(bundle['exact']):.4e}]")
    return bundle

if __name__ == "__main__":
    run_sampling(200, 42, COMPARISON_CACHE)
