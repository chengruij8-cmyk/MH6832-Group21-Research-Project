#!/usr/bin/env python
"""Shared risk-evaluation metrics module aligned with Protocol v2 and Risk Evaluation (Jiang).

Conventions:
  1. Primary random variable is cumulative discounted reward `G = sum_{t=0}^{T-1} gamma^t r_t`
     (`gamma = 0.99`), explicitly distinguished from undiscounted trading P&L `sum_{t=0}^{T-1} r_t`.
  2. Lower-tail Conditional Value-at-Risk:
         CVaR_alpha(G) = (1 / alpha) * integral_0^alpha F_G^{-1}(u) du   (higher is better).
     For an empirical sample `x_(0) <= x_(1) <= ... <= x_(N-1)` of size `N`, `F_G^{-1}(u)` is
     piecewise constant on `[i/N, (i+1)/N)`, giving exact fractional boundary weighting:
         CVaR_alpha(G) = (sum_{i=0}^{k-1} x_(i) + (alpha*N - k) * x_(k)) / (alpha * N),
     where `k = floor(alpha * N)`. When `alpha * N` is an integer, the fractional term vanishes.
  3. Reported core metrics on `G`:
       - `mean`: E[G]
       - `cvar_20`: CVaR_0.20(G)
       - `cvar_05`: CVaR_0.05(G)
       - `common_score`: 0.5 * E[G] + 0.5 * CVaR_0.20(G)
       - `sd`: within-seed episode standard deviation SD(G) (`ddof=1` across test paths)
       - `loss_prob`: P(G < 0)
  4. Across-seed uncertainty:
     Episodes (`N = 10,000` shared CRN test paths per seed) are NEVER treated as independent
     training runs. Summary statistics aggregate per-seed estimates across independent training
     seeds (`seeds = 1, 2, 3`) via `across_seed_mean`, `across_seed_sd` (`ddof=1`), `across_seed_min`,
     and `across_seed_max`.
  5. Drawdown note:
     `TradingEnv-v0` has no initial capital endowment `W_0 > 0` and records intermediate rewards
     `r_t = -a_t * P_t - phi * a_t^2` (`t < T-1`) as raw trade cashflows rather than mark-to-market
     wealth increments (inventory value `q_T * P_T - psi * q_T^2` settles only at maturity `T`).
     Because no consistent positive wealth path exists, drawdown is omitted per protocol.
"""
import math
from typing import Dict

import numpy as np


def empirical_cvar_lower_tail(x: np.ndarray, alpha: float) -> float:
    """Exact empirical lower-tail CVaR_alpha(x) = (1/alpha) int_0^alpha F_x^{-1}(u) du with fractional boundary weight."""
    arr = np.asarray(x, dtype=np.float64)
    n = arr.size
    if n == 0:
        raise ValueError("Cannot compute CVaR of an empty sample.")
    if not (0.0 < alpha <= 1.0):
        raise ValueError(f"alpha must be in (0, 1], got {alpha}")
    xs = np.sort(arr)
    if alpha >= 1.0:
        return float(np.mean(xs))
    exact_count = alpha * n
    k = int(math.floor(exact_count))
    frac = exact_count - k
    total = float(np.sum(xs[:k])) if k > 0 else 0.0
    if frac > 0.0 and k < n:
        total += frac * float(xs[k])
    return total / exact_count


def evaluate_return_sample(G: np.ndarray, undiscounted_pnl: np.ndarray | None = None) -> Dict[str, float]:
    """Compute Jiang's required risk metrics on cumulative discounted reward G (and P&L comparison if provided)."""
    g = np.asarray(G, dtype=np.float64)
    mean_g = float(np.mean(g))
    cvar20 = empirical_cvar_lower_tail(g, 0.20)
    cvar05 = empirical_cvar_lower_tail(g, 0.05)
    common = 0.5 * mean_g + 0.5 * cvar20
    sd_ep = float(np.std(g, ddof=1))
    loss_p = float(np.mean(g < 0.0))

    out: Dict[str, float] = {
        "mean": mean_g,
        "cvar_20": cvar20,
        "cvar_05": cvar05,
        "common_score": common,
        "sd": sd_ep,
        "loss_prob": loss_p,
        "cvar_10": empirical_cvar_lower_tail(g, 0.10),
        "cvar_50": empirical_cvar_lower_tail(g, 0.50),
        "median": float(np.median(g)),
        "min_return": float(np.min(g)),
        "max_return": float(np.max(g)),
    }
    if undiscounted_pnl is not None:
        pnl = np.asarray(undiscounted_pnl, dtype=np.float64)
        mean_pnl = float(np.mean(pnl))
        cvar20_pnl = empirical_cvar_lower_tail(pnl, 0.20)
        cvar05_pnl = empirical_cvar_lower_tail(pnl, 0.05)
        out.update({
            "undiscounted_pnl_mean": mean_pnl,
            "undiscounted_pnl_cvar_20": cvar20_pnl,
            "undiscounted_pnl_cvar_05": cvar05_pnl,
            "undiscounted_pnl_sd": float(np.std(pnl, ddof=1)),
            "undiscounted_pnl_loss_prob": float(np.mean(pnl < 0.0)),
            "discount_gap_G_minus_pnl_mean": float(np.mean(g - pnl)),
        })
    return out
