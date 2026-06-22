"""Exact FNR objective and feasibility constraints (DP evaluation)."""

from __future__ import annotations

from typing import Any

import numpy as np

from model import load_input


def prepare_arrays(data: dict[str, Any]) -> dict[str, np.ndarray]:
    """Precompute numpy arrays used by objective / approx / solver."""
    agents = data["agents"]
    return {
        "costs": np.array([a["cost"] for a in agents], dtype=float),
        "accuracies": np.array([a["accuracy"] for a in agents], dtype=float),
        "normal_accuracies": np.array([a["hat_accuracy"] for a in agents], dtype=float),
        "blind_probs": np.array([a["rho"] for a in agents], dtype=float),
        "vote_weights": np.array([a["vote_weight"] for a in agents], dtype=float),
        "alpha": float(data["params"]["alpha"]),
        "c_max": float(data["params"]["C_max"]),
    }


def _binomial_pmf(num_trials: int, success_prob: float) -> np.ndarray:
    """Binomial(n, p) PMF via recurrence; avoids comb() overflow for large n."""
    if num_trials == 0:
        return np.array([1.0])

    pmf = np.zeros(num_trials + 1, dtype=float)
    if success_prob <= 0.0:
        pmf[0] = 1.0
        return pmf
    if success_prob >= 1.0:
        pmf[num_trials] = 1.0
        return pmf

    pmf[0] = (1.0 - success_prob) ** num_trials
    p_over_q = success_prob / (1.0 - success_prob)
    for k in range(num_trials):
        pmf[k + 1] = pmf[k] * (num_trials - k) / (k + 1) * p_over_q
    return pmf


def _blindspot_binomial_pmf(
    num_trials: int,
    normal_success_prob: float,
    blind_prob: float,
) -> np.ndarray:
    """
    PMF of correct-vote count k under the blind-spot mixture:
      - blind scenario (prob rho): k = 0
      - normal scenario (prob 1-rho): k ~ Binomial(num_trials, hat_a)
    """
    base = _binomial_pmf(num_trials, normal_success_prob)
    mixed = (1.0 - blind_prob) * base
    mixed[0] += blind_prob
    return mixed


def vote_distribution(
    x: np.ndarray,
    agents: list[dict[str, Any]],
) -> np.ndarray:
    """h(K | X): PMF of total invalid votes S under blind-spot mixture voting."""
    x = np.asarray(x, dtype=int).reshape(-1)
    max_votes = int(np.dot([a["vote_weight"] for a in agents], x))
    dp = np.zeros(max_votes + 1, dtype=float)
    dp[0] = 1.0

    for i, count in enumerate(x):
        count = int(count)
        if count == 0:
            continue

        vote_weight = int(agents[i]["vote_weight"])
        normal_success_prob = float(agents[i]["hat_accuracy"])
        blind_prob = float(agents[i]["rho"])
        instance_pmf = _blindspot_binomial_pmf(count, normal_success_prob, blind_prob)

        new_dp = np.zeros(max_votes + 1, dtype=float)
        for current_votes, prob in enumerate(dp):
            if prob == 0.0:
                continue
            for correct_instances, instance_prob in enumerate(instance_pmf):
                added_votes = correct_instances * vote_weight
                new_dp[current_votes + added_votes] += prob * instance_prob
        dp = new_dp

    return dp


def threshold(x: np.ndarray, agents: list[dict[str, Any]], alpha: float) -> int:
    """Discrete legal-vote cutoff T(X) = floor(alpha * total vote capacity)."""
    x = np.asarray(x, dtype=int).reshape(-1)
    total_votes = sum(int(agents[i]["vote_weight"]) * int(x[i]) for i in range(len(agents)))
    return int(alpha * total_votes)


def total_cost(x: np.ndarray, data: dict[str, Any] | None = None) -> float:
    if data is None:
        data = load_input()
    arr = prepare_arrays(data)
    x = np.asarray(x, dtype=float).reshape(-1)
    return float(arr["costs"] @ x)


def constraint(x: np.ndarray, data: dict[str, Any] | None = None) -> bool:
    """True if sum(c_i X_i) <= C_max and X_i are non-negative integers."""
    if data is None:
        data = load_input()

    x = np.asarray(x, dtype=float).reshape(-1)
    agents = data["agents"]
    arr = prepare_arrays(data)

    if x.shape[0] != len(agents):
        return False
    if np.any(x < 0):
        return False
    if not np.allclose(x, np.round(x)):
        return False

    return float(arr["costs"] @ x) <= arr["c_max"]


def objective_func(
    x: np.ndarray,
    data: dict[str, Any] | None = None,
) -> float:
    """
    Exact false negative rate F(X) via DP.

    FNR = P(S <= T(X) | invalid output).
    """
    if data is None:
        data = load_input()

    x = np.asarray(x, dtype=int).reshape(-1)
    agents = data["agents"]
    params = data["params"]

    if x.shape[0] != len(agents):
        raise ValueError(f"Expected length {len(agents)}, got {x.shape[0]}")

    vote_pmf = vote_distribution(x, agents)
    cutoff = threshold(x, agents, float(params["alpha"]))
    return float(vote_pmf[: cutoff + 1].sum())