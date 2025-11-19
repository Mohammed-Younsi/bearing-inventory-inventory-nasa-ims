# src/models/gamma_process.py

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Literal, Optional, Tuple

import numpy as np
import pandas as pd


@dataclass
class GammaParams:
    """
    Parameters of a (discrete-time) Gamma degradation process:

        ΔH_t ~ Gamma(shape = c * Δt, scale = beta)

    For our IMS case we usually take Δt = 1 (one snapshot step),
    so increments over a single step have:

        mean  = c * beta
        var   = c * beta^2
    """
    c: float      # shape rate parameter (>0)
    beta: float   # scale parameter (>0)


# --------------------------------------------------------------------------- #
# Increments from HI trajectories
# --------------------------------------------------------------------------- #

def compute_increments(
    df_hi: pd.DataFrame,
    hi_col: str = "hi_norm",
    group_cols: Tuple[str, ...] = ("dataset", "channel"),
    t_col: str = "t_index",
) -> pd.DataFrame:
    """
    Given a DataFrame with a health indicator trajectory per (dataset, channel),
    compute increments ΔH and Δt.

    Input df columns expected:
      - hi_col    : health index (e.g. 'hi_norm' or 'hi_smooth')
      - t_col     : time index (e.g. 't_index')
      - group_cols: trajectory identifiers (dataset, channel, ...)

    Returns a DataFrame with columns:
      - group_cols...
      - t_prev, t_curr, dt
      - hi_prev, hi_curr, dH
    """
    df = df_hi.copy()

    required_cols = set(group_cols) | {hi_col, t_col}
    missing = required_cols - set(df.columns)
    if missing:
        raise KeyError(f"Missing required columns for increments: {missing}")

    df = df.sort_values(list(group_cols) + [t_col]).reset_index(drop=True)

    # Lagged values per trajectory
    df["hi_prev"] = (
        df.groupby(list(group_cols), group_keys=False)[hi_col]
        .shift(1)
    )
    df["t_prev"] = (
        df.groupby(list(group_cols), group_keys=False)[t_col]
        .shift(1)
    )

    # Drop the first point of each trajectory (no previous)
    df = df.dropna(subset=["hi_prev", "t_prev"]).copy()

    df["hi_curr"] = df[hi_col]
    df["t_curr"] = df[t_col].astype(float)

    df["dH"] = df["hi_curr"] - df["hi_prev"]
    df["dt"] = df["t_curr"] - df["t_prev"]

    # Filter to positive increments only (Gamma process is monotone)
    df = df[df["dH"] > 0].copy()
    df = df[df["dt"] > 0].copy()

    return df.reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Moment-matching estimation of Gamma parameters
# --------------------------------------------------------------------------- #

def _fit_gamma_moments_1d(
    dH: np.ndarray,
    dt: np.ndarray,
    min_positive: float = 1e-8,
) -> Optional[GammaParams]:
    """
    Fit Gamma process parameters (c, beta) using moment matching on increments.

    For increments over Δt:

        E[ΔH | Δt] = c * beta * Δt
        Var[ΔH | Δt] = c * beta^2 * Δt

    For now we assume Δt = 1 (or all equal) and estimate using:

        m = mean(ΔH), v = var(ΔH)
        c = m^2 / v
        beta = v / m

    Returns None if not enough positive increments or degenerate.
    """
    dH = np.asarray(dH, dtype=float)
    dt = np.asarray(dt, dtype=float)

    # Keep only strictly positive dt and dH
    mask = (dH > min_positive) & (dt > 0)
    dH = dH[mask]
    dt = dt[mask]

    if dH.size < 5:
        # Not enough increments for a stable estimate
        return None

    m = float(np.mean(dH))
    v = float(np.var(dH, ddof=1))  # sample variance

    if v <= 0 or m <= 0:
        return None

    c = m * m / v
    beta = v / m

    if c <= 0 or beta <= 0:
        return None

    return GammaParams(c=c, beta=beta)


def fit_gamma_moments(
    df_increments: pd.DataFrame,
    group_cols: Optional[Tuple[str, ...]] = None,
    min_positive: float = 1e-8,
) -> pd.DataFrame:
    """
    Fit Gamma process parameters using moment matching.

    Parameters
    ----------
    df_increments:
        DataFrame from compute_increments() with columns:
          - 'dH', 'dt'
          - group_cols (if per-group fitting is desired)
    group_cols:
        If None:
            Fit a single global (c, beta) using all increments.
        Else:
            Fit separate (c, beta) per group defined by these columns.

    Returns
    -------
    df_params : DataFrame
        If group_cols is None: one row with columns ['c', 'beta'].
        Otherwise: one row per group with group_cols + ['c', 'beta'].
    """
    if df_increments.empty:
        raise ValueError("df_increments is empty; nothing to fit.")

    if group_cols is None:
        params = _fit_gamma_moments_1d(
            df_increments["dH"].to_numpy(),
            df_increments["dt"].to_numpy(),
            min_positive=min_positive,
        )
        if params is None:
            raise ValueError("Failed to fit Gamma parameters (global).")
        return pd.DataFrame([{"c": params.c, "beta": params.beta}])

    # Per-group fitting
    rows = []
    for keys, group in df_increments.groupby(list(group_cols)):
        if not isinstance(keys, tuple):
            keys = (keys,)
        params = _fit_gamma_moments_1d(
            group["dH"].to_numpy(),
            group["dt"].to_numpy(),
            min_positive=min_positive,
        )
        if params is None:
            continue
        row = {col: val for col, val in zip(group_cols, keys)}
        row["c"] = params.c
        row["beta"] = params.beta
        rows.append(row)

    if not rows:
        raise ValueError("Failed to fit Gamma parameters for any group.")

    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Simulation of Gamma degradation paths
# --------------------------------------------------------------------------- #

def simulate_gamma_path(
    params: GammaParams,
    L: float,
    n_steps: int = 1000,
    dt: float = 1.0,
    random_state: Optional[np.random.Generator] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Simulate one Gamma degradation path H(t) until either:

      - hitting threshold L, or
      - reaching n_steps.

    Returns
    -------
    t : np.ndarray
        Time grid (length <= n_steps + 1).
    H : np.ndarray
        Health index values at those times.
    """
    if random_state is None:
        random_state = np.random.default_rng()

    c, beta = params.c, params.beta

    t_vals = [0.0]
    H_vals = [0.0]

    H = 0.0
    t = 0.0

    for _ in range(n_steps):
        # Delta H ~ Gamma(shape = c * dt, scale = beta)
        shape = c * dt
        scale = beta
        dH = random_state.gamma(shape=shape, scale=scale)
        H = H + dH
        t = t + dt

        t_vals.append(t)
        H_vals.append(H)

        if H >= L:
            break

    return np.array(t_vals, dtype=float), np.array(H_vals, dtype=float)

def simulate_ttf(
    params: GammaParams,
    L: float = 1.0,
    n_paths: int = 10_000,
    dt: float = 1.0,
    random_state: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """
    Simulate time-to-failure (TTF) for a Gamma degradation process starting at H=0.

    Failure occurs when H(t) first exceeds threshold L.

    Returns
    -------
    ttf : np.ndarray of shape (n_paths,)
        Simulated failure times in the same units as dt (snapshot steps).
    """
    if random_state is None:
        random_state = np.random.default_rng()

    c, beta = params.c, params.beta

    ttf = np.empty(n_paths, dtype=float)

    for i in range(n_paths):
        H = 0.0
        t = 0.0
        # Run until failure; in practice, H will hit L fairly quickly
        while H < L:
            shape = c * dt
            dH = random_state.gamma(shape=shape, scale=beta)
            H += dH
            t += dt
        ttf[i] = t

    return ttf


def simulate_rul_given_state(
    params: GammaParams,
    H0: float,
    L: float = 1.0,
    n_paths: int = 10_000,
    dt: float = 1.0,
    random_state: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """
    Simulate Remaining Useful Life (RUL) given current health index H0.

    We assume:
      - The underlying Gamma process is stationary (same c, beta).
      - H0 < L (otherwise RUL is 0).

    Implementation trick:
      - Shift the origin: define residual threshold L_res = L - H0.
      - Simulate a Gamma process starting from 0 until it hits L_res.
      - The hitting time distribution is the same as the RUL distribution.
    """
    if H0 >= L:
        # Already failed or at threshold
        return np.zeros(n_paths, dtype=float)

    L_res = L - H0
    return simulate_ttf(
        params=params,
        L=L_res,
        n_paths=n_paths,
        dt=dt,
        random_state=random_state,
    )

