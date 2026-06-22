"""
Approximate FNR objectives for optimization and evaluation.

Solver default: **saddlepoint** (Lugannani–Rice) for continuous NLP.

Diagnostics: ``approx_sample.py`` (sampling) and ``approx_plot.py`` (figures).
"""

from __future__ import annotations

from math import erf, sqrt

import numpy as np
from scipy import special
from scipy.optimize import root_scalar

from objective import prepare_arrays

from model import load_input

# Floor for log-objective (continuous NLP); keeps SLSQP gradients finite.
_LOG_FLOOR = 1e-300


def _normal_cdf(z: float | np.ndarray) -> np.ndarray:
    z = np.asarray(z, dtype=float)
    return 0.5 * (1.0 + erf(z / sqrt(2.0)))


def _normal_pdf(z: float | np.ndarray) -> np.ndarray:
    z = np.asarray(z, dtype=float)
    return np.exp(-0.5 * z * z) / sqrt(2.0 * np.pi)


def moments(
    x: np.ndarray,
    vote_weights: np.ndarray,
    accuracies: np.ndarray,
    blind_probs: np.ndarray,
) -> tuple[float, float, float]:
    """Mean, variance, and third cumulant of S under blind-spot mixture."""
    x = np.asarray(x, dtype=float).reshape(-1)
    v = vote_weights
    hat_a = accuracies
    rho = blind_probs
    p = 1.0 - rho

    # Per-agent normal-scene Binomial moments for count k_i.
    m1 = x * hat_a
    m2 = x * hat_a * (1.0 - hat_a) + m1 * m1
    m3 = (
        x * hat_a * (1.0 - hat_a) * (1.0 - 2.0 * hat_a)
        + 3.0 * x * x * hat_a * hat_a * (1.0 - hat_a)
        + m1 * m1 * m1
    )

    # Mixture raw moments for Y_i = Z_i * k_i, Z_i~Bernoulli(1-rho_i).
    y1 = p * m1
    y2 = p * m2
    y3 = p * m3

    # Scale from counts to votes: S_i = v_i * Y_i.
    s1 = v * y1
    s2 = (v**2) * y2
    s3 = (v**3) * y3

    mu = float(np.sum(s1))
    var = float(np.sum(s2 - s1 * s1))
    k3 = float(np.sum(s3 - 3.0 * s1 * s2 + 2.0 * s1 * s1 * s1))
    return mu, var, k3


def threshold_value(
    x: np.ndarray,
    vote_weights: np.ndarray,
    alpha: float,
    *,
    continuous: bool,
) -> float:
    """Legal cutoff; continuous relaxation drops floor on total vote capacity."""
    total = float(np.dot(vote_weights, np.asarray(x, dtype=float)))
    if continuous:
        return alpha * total
    return float(int(alpha * total))


def approx_normal(
    x: np.ndarray,
    data: dict | None = None,
    *,
    continuous: bool = False,
    continuity_correction: float = 0.5,
) -> float:
    if data is None:
        data = load_input()
    arr = prepare_arrays(data)
    x = np.asarray(x, dtype=float).reshape(-1)
    t_cut = threshold_value(x, arr["vote_weights"], arr["alpha"], continuous=continuous)
    mu, var, _ = moments(x, arr["vote_weights"], arr["normal_accuracies"], arr["blind_probs"])

    if var <= 0.0:
        return 1.0 if t_cut >= mu else 0.0
    z = (t_cut + continuity_correction - mu) / sqrt(var)
    return float(_normal_cdf(z))


def approx_edgeworth(
    x: np.ndarray,
    data: dict | None = None,
    *,
    continuous: bool = False,
    continuity_correction: float = 0.5,
) -> float:
    """Edgeworth FNR approximation; default choice for continuous NLP."""
    if data is None:
        data = load_input()
    arr = prepare_arrays(data)
    x = np.asarray(x, dtype=float).reshape(-1)
    t_cut = threshold_value(x, arr["vote_weights"], arr["alpha"], continuous=continuous)
    mu, var, k3 = moments(
        x,
        arr["vote_weights"],
        arr["normal_accuracies"],
        arr["blind_probs"],
    )

    if var <= 0.0:
        return 1.0 if t_cut >= mu else 0.0

    sigma = sqrt(var)
    z = (t_cut + continuity_correction - mu) / sigma
    gamma1 = k3 / (sigma**3)
    base = _normal_cdf(z)
    correction = _normal_pdf(z) * (gamma1 / 6.0) * (z * z - 1.0)
    return float(np.clip(base - correction, 0.0, 1.0))


def _cgf_and_derivatives(
    x: np.ndarray,
    vote_weights: np.ndarray,
    normal_accuracies: np.ndarray,
    blind_probs: np.ndarray,
    s: float,
) -> tuple[float, float, float]:
    """CGF K(s) and first two derivatives under blind-spot mixture."""
    x = np.asarray(x, dtype=float).reshape(-1)
    v = np.asarray(vote_weights, dtype=float)
    hat_a = np.asarray(normal_accuracies, dtype=float)
    rho = np.asarray(blind_probs, dtype=float)
    p = 1.0 - rho

    sv = np.clip(s * v, -700.0, 700.0)
    exp_sv = np.exp(sv)
    a_s = (1.0 - hat_a) + hat_a * exp_sv
    a_s = np.maximum(a_s, 1e-300)

    log_b = x * np.log(a_s)
    b = np.exp(np.clip(log_b, -700.0, 700.0))
    m = rho + p * b
    m = np.maximum(m, 1e-300)

    q = hat_a * v * exp_sv / a_s
    q_prime = v * q - q * q

    d_b = b * x * q
    d2_b = b * (x * q_prime + (x * q) * (x * q))
    d_m = p * d_b
    d2_m = p * d2_b

    k = float(np.sum(np.log(m)))
    k1 = float(np.sum(d_m / m))
    k2 = float(np.sum(d2_m / m - (d_m / m) ** 2))
    return k, k1, k2


def _find_saddle_s(
    x: np.ndarray,
    vote_weights: np.ndarray,
    normal_accuracies: np.ndarray,
    blind_probs: np.ndarray,
    x_target: float,
    mu: float,
) -> float:
    """Solve K'(s) = x_target via bracketed root finding (K' increasing in s)."""
    if x_target >= mu:
        return 0.0

    def residual(s: float) -> float:
        return (
            _cgf_and_derivatives(
                x,
                vote_weights,
                normal_accuracies,
                blind_probs,
                s,
            )[1]
            - x_target
        )

    lo, hi = -3.0, 0.0
    while residual(lo) > 0.0:
        lo -= 2.0

    sol = root_scalar(residual, bracket=(lo, hi), method="brentq", xtol=1e-12)
    return float(sol.root)


def approx_saddlepoint(
    x: np.ndarray,
    data: dict | None = None,
    continuous: bool = False,
    continuity_correction: float = 0.5,
) -> float:
    """
    Lugannani–Rice saddlepoint approximation for P(S <= T).

    Designed for extreme left tails where Edgeworth underflows or collapses.
    """
    if data is None:
        data = load_input()
    arr = prepare_arrays(data)
    x = np.asarray(x, dtype=float).reshape(-1)
    v = arr["vote_weights"]
    hat_a = arr["normal_accuracies"]
    rho = arr["blind_probs"]
    t_cut = threshold_value(x, v, arr["alpha"], continuous=continuous)
    x_target = t_cut + continuity_correction
    mu, var, _ = moments(x, v, hat_a, rho)

    if var <= 0.0:
        return 1.0 if t_cut >= mu else 0.0
    if x_target >= mu:
        return 0.5

    s = _find_saddle_s(x, v, hat_a, rho, x_target, mu)
    k, _, k2 = _cgf_and_derivatives(x, v, hat_a, rho, s)

    inner = max(2.0 * (s * x_target - k), 0.0)
    w = float(np.sign(s) * sqrt(inner))
    u = s * sqrt(k2)

    base = float(special.ndtr(w))
    tail = float(_normal_pdf(w) * (1.0 / w - 1.0 / u))
    return float(base + tail)


def approx_log_objective(
    x: np.ndarray,
    data: dict | None = None,
    continuous: bool = False,
) -> float:
    """Log saddlepoint FNR for continuous NLP (stable in extreme left tails)."""
    p = approx_saddlepoint(x, data, continuous=continuous)
    return float(np.log(max(p, _LOG_FLOOR)))
