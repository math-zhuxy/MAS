"""
Solve min F(X) s.t. budget using:
  1) Continuous relaxation of saddlepoint FNR approximation
  2) NLP (SLSQP)
  3) Round + repair budget
  4) Local search on exact DP objective
"""

from __future__ import annotations

import time
import numpy as np
from scipy.optimize import minimize

from approx import approx_log_objective
from model import AlgResult
from objective import constraint, objective_func, prepare_arrays, total_cost

def _upper_bounds(arr: dict[str, np.ndarray]) -> list[tuple[float, float]]:
    """Per-variable upper bound from budget."""
    costs = arr["costs"]
    c_max = arr["c_max"]
    return [(0.0, max(1.0, c_max / costs[i])) for i in range(len(costs))]


def solve_continuous(
    data: dict,
    x0: np.ndarray | None = None,
) -> np.ndarray:
    """Minimize log saddlepoint FNR over x >= 0 (continuous, no floor on T)."""
    arr = prepare_arrays(data)
    n = len(arr["costs"])
    bounds = _upper_bounds(arr)

    if x0 is None:
        # Start from equal budget split on top-accuracy agents
        acc = arr["accuracies"]
        costs = arr["costs"]
        order = np.argsort(-acc)
        x0 = np.zeros(n)
        remaining = arr["c_max"]
        for i in order:
            cap = min(bounds[i][1], remaining / costs[i] if costs[i] > 0 else 0)
            x0[i] = cap * 0.25
            remaining -= x0[i] * costs[i]
        x0 = np.maximum(x0, 0.1)

    def fun(x: np.ndarray) -> float:
        return approx_log_objective(x, data, continuous=True)

    constraints = [
        {
            "type": "ineq",
            "fun": lambda x: arr["c_max"] - arr["costs"] @ x,
        }
    ]

    res = minimize(
        fun,
        x0,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"maxiter": 500, "ftol": 1e-8},
    )
    x_cont = np.maximum(res.x, 0.0)
    return x_cont


def scale_to_budget(x_cont: np.ndarray, data: dict) -> np.ndarray:
    """Scale continuous x upward to saturate budget (keeps relative mix)."""
    arr = prepare_arrays(data)
    x_cont = np.maximum(np.asarray(x_cont, dtype=float), 0.0)
    spent = float(arr["costs"] @ x_cont)
    if spent > 1e-9 and spent < arr["c_max"]:
        x_cont = x_cont * (arr["c_max"] / spent)
    return x_cont


def round_decision(x_cont: np.ndarray, data: dict) -> np.ndarray:
    """
    Budget-aware rounding: floor then assign extra copies by largest fractional part.
    Avoids naive round() blowing the budget when many X_i* ≈ 0.5–1.5.
    """
    arr = prepare_arrays(data)
    costs = arr["costs"]
    c_max = arr["c_max"]
    x_cont = np.maximum(np.asarray(x_cont, dtype=float), 0.0)

    x = np.floor(x_cont).astype(int)
    remaining = c_max - float(costs @ x)
    if remaining < 0:
        return repair_budget(x, data)

    frac = x_cont - x
    order = np.argsort(-frac)
    for i in order:
        while remaining + 1e-9 >= costs[i]:
            x[i] += 1
            remaining -= costs[i]
    return x


def repair_budget(x: np.ndarray, data: dict) -> np.ndarray:
    """Ensure sum c_i x_i <= C_max by dropping copies (high cost / low accuracy first)."""
    arr = prepare_arrays(data)
    x = np.asarray(x, dtype=int).copy()
    costs = arr["costs"]
    acc = arr["accuracies"]

    # Priority: remove expensive, inaccurate agents first
    priority = np.argsort(-costs / np.maximum(acc, 1e-6))

    while float(costs @ x) > arr["c_max"] + 1e-9:
        reduced = False
        for i in priority:
            if x[i] > 0:
                x[i] -= 1
                reduced = True
                if float(costs @ x) <= arr["c_max"]:
                    break
        if not reduced:
            break
    return x


def local_refine_exact(
    x: np.ndarray,
    data: dict,
    max_passes: int = 50,
) -> tuple[np.ndarray, int]:
    """Coordinate +/-1 search on exact objective within budget."""
    x = np.asarray(x, dtype=int).copy()
    n = len(x)
    steps = 0
    best_f = objective_func(x, data)

    for _ in range(max_passes):
        improved = False
        for i in range(n):
            for delta in (-1, 1):
                trial = x.copy()
                trial[i] += delta
                if trial[i] < 0 or not constraint(trial, data):
                    continue
                f = objective_func(trial, data)
                steps += 1
                if f < best_f - 1e-15:
                    x = trial
                    best_f = f
                    improved = True
        if not improved:
            break
    return x, steps


def solve(data: dict) -> AlgResult:
    """
    Full pipeline:
      continuous saddlepoint NLP -> round -> repair -> exact local refine.
    """
    t0 = time.perf_counter()
    x_cont = solve_continuous(data)
    x_scaled = scale_to_budget(x_cont, data)
    x_round = round_decision(x_scaled, data)
    if not constraint(x_round, data):
        x_round = repair_budget(x_round, data)
    x_final, _ = local_refine_exact(x_round, data)

    x = np.asarray(x_final, dtype=int).reshape(-1)
    result = AlgResult(
        name="proposed",
        x=x,
        exact_fnr=objective_func(x, data),
        cost=total_cost(x, data),
        runtime_sec=time.perf_counter() - t0,
    )

    return result
