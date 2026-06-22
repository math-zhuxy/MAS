"""Simple baseline heuristics for committee configuration."""

from __future__ import annotations

import time
import numpy as np

from objective import constraint, prepare_arrays, objective_func, total_cost
from model import AlgResult

def _pack(name: str,x: np.ndarray,data: dict,runtime_sec: float) -> AlgResult:
    x = np.asarray(x, dtype=int).reshape(-1)
    return AlgResult(
        name=name,
        x=x,
        exact_fnr=objective_func(x, data),
        cost=total_cost(x, data),
        runtime_sec=runtime_sec
    )


def baseline_best_single(data: dict) -> AlgResult:
    """Spend the full budget on a single agent; pick the one with lowest exact FNR."""
    t0 = time.perf_counter()
    arr = prepare_arrays(data)
    n = len(arr["costs"])
    costs = arr["costs"]
    c_max = arr["c_max"]

    best_x: np.ndarray | None = None
    best_fnr = float("inf")

    for i in range(n):
        if costs[i] <= 0:
            continue
        x = np.zeros(n, dtype=int)
        x[i] = int(c_max // costs[i])
        if x[i] <= 0:
            continue
        fnr = objective_func(x, data)
        if fnr < best_fnr:
            best_fnr = fnr
            best_x = x

    if best_x is None:
        best_x = np.zeros(n, dtype=int)

    return _pack("best_single", best_x, data, time.perf_counter() - t0)


def baseline_greedy_ratio(data: dict) -> AlgResult:
    """Fill budget by descending accuracy/cost without evaluating FNR each step."""
    t0 = time.perf_counter()
    arr = prepare_arrays(data)
    n = len(arr["costs"])
    costs = arr["costs"]
    acc = arr["accuracies"]
    x = np.zeros(n, dtype=int)
    order = np.argsort(-acc / np.maximum(costs, 1e-12))

    improved = True
    while improved:
        improved = False
        for i in order:
            trial = x.copy()
            trial[i] += 1
            if constraint(trial, data):
                x = trial
                improved = True

    return _pack("greedy_ratio", x, data, time.perf_counter() - t0)


def baseline_uniform(data: dict) -> AlgResult:
    """Assign the same copy count to every agent while staying within budget."""
    t0 = time.perf_counter()
    arr = prepare_arrays(data)
    n = len(arr["costs"])
    costs = arr["costs"]
    c_max = arr["c_max"]
    total_unit_cost = float(np.sum(costs))
    k = int(c_max // total_unit_cost) if total_unit_cost > 0 else 0
    x = np.full(n, k, dtype=int)
    return _pack("uniform", x, data, time.perf_counter() - t0)


def _repair_budget(x: np.ndarray, data: dict) -> np.ndarray:
    from solver import repair_budget

    return repair_budget(x, data)


def baseline_proportional_accuracy(data: dict) -> AlgResult:
    """Allocate integer copies proportional to marginal accuracy, then repair budget."""
    t0 = time.perf_counter()
    arr = prepare_arrays(data)
    n = len(arr["costs"])
    costs = arr["costs"]
    acc = arr["accuracies"]
    c_max = arr["c_max"]

    denom = float(np.sum(costs * acc))
    if denom <= 0:
        x = np.zeros(n, dtype=int)
    else:
        scale = c_max / denom
        x = np.floor(scale * acc).astype(int)

    if float(costs @ x) > c_max + 1e-9:
        x = _repair_budget(x, data)

    remaining = c_max - float(costs @ x)
    order = np.argsort(-acc)
    for i in order:
        while remaining + 1e-9 >= costs[i]:
            x[i] += 1
            remaining -= costs[i]

    if float(costs @ x) > c_max + 1e-9:
        x = _repair_budget(x, data)

    return _pack("proportional_accuracy", x, data, time.perf_counter() - t0)


def baseline_greedy_marginal_efficiency(data: dict) -> AlgResult:
    """Fill budget by largest FNR drop per cost; fall back to accuracy/cost when stuck."""
    t0 = time.perf_counter()
    arr = prepare_arrays(data)
    n = len(arr["costs"])
    costs = arr["costs"]
    acc = arr["accuracies"]
    c_max = arr["c_max"]
    ratio_order = np.argsort(-acc / np.maximum(costs, 1e-12))

    x = np.zeros(n, dtype=int)
    current_fnr = objective_func(x, data)

    while float(costs @ x) < c_max - 1e-9:
        best_i: int | None = None
        best_score = -1.0
        best_fnr = current_fnr

        for i in range(n):
            trial = x.copy()
            trial[i] += 1
            if not constraint(trial, data):
                continue
            fnr = objective_func(trial, data)
            delta = current_fnr - fnr
            if delta <= 1e-15:
                continue
            score = delta / costs[i]
            if score > best_score:
                best_score = score
                best_fnr = fnr
                best_i = i

        if best_i is not None:
            x[best_i] += 1
            current_fnr = best_fnr
            continue

        trial = x.copy()
        for i in ratio_order:
            candidate = trial.copy()
            candidate[i] += 1
            if constraint(candidate, data):
                trial = candidate
                break
        else:
            break

        if np.array_equal(trial, x):
            break

        x = trial
        current_fnr = objective_func(x, data)

    return _pack("marginal_efficiency", x, data, time.perf_counter() - t0)