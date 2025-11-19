# src/features/hi_extraction.py

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd


# --------------------------------------------------------------------------- #
# Basic statistics on a 1D vibration signal
# --------------------------------------------------------------------------- #

def rms(signal: np.ndarray) -> float:
    """Root-mean-square."""
    signal = np.asarray(signal, dtype=float)
    return float(np.sqrt(np.mean(signal ** 2)))


def mean(signal: np.ndarray) -> float:
    signal = np.asarray(signal, dtype=float)
    return float(np.mean(signal))


def variance(signal: np.ndarray) -> float:
    signal = np.asarray(signal, dtype=float)
    return float(np.var(signal, ddof=0))


def skewness(signal: np.ndarray) -> float:
    signal = np.asarray(signal, dtype=float)
    m = np.mean(signal)
    s = np.std(signal, ddof=0)
    if s == 0:
        return 0.0
    z = (signal - m) / s
    return float(np.mean(z ** 3))


def kurtosis(signal: np.ndarray) -> float:
    """
    Excess kurtosis (kurt - 3), similar to scipy.stats.kurtosis(fisher=True).
    """
    signal = np.asarray(signal, dtype=float)
    m = np.mean(signal)
    s = np.std(signal, ddof=0)
    if s == 0:
        return 0.0
    z = (signal - m) / s
    return float(np.mean(z ** 4) - 3.0)


def crest_factor(signal: np.ndarray) -> float:
    """Peak-to-RMS ratio."""
    signal = np.asarray(signal, dtype=float)
    r = rms(signal)
    if r == 0:
        return 0.0
    peak = np.max(np.abs(signal))
    return float(peak / r)


# --------------------------------------------------------------------------- #
# Health indicator configuration
# --------------------------------------------------------------------------- #

@dataclass
class HIConfig:
    """
    Configuration for HI extraction and cleaning.

    hi_source:
        Which basic feature to use as the primary health indicator.
        One of: 'rms', 'kurtosis', 'crest'.
    smoothing_span:
        EWMA span (in snapshots) for smoothing.
    group_cols:
        Columns that define a degradation trajectory (default: dataset + channel).
    """
    hi_source: Literal["rms", "kurtosis", "crest"] = "rms"
    smoothing_span: int = 10
    group_cols: tuple[str, ...] = ("dataset", "channel")


# --------------------------------------------------------------------------- #
# Health indicator computation + cleaning
# --------------------------------------------------------------------------- #

def compute_basic_features(df_snapshots: pd.DataFrame) -> pd.DataFrame:
    """
    Given the raw snapshot-level DataFrame (from load_ims_dump),
    compute basic features per row and return a new DataFrame.

    Expected input columns:
        - 'signal': np.ndarray
        - 'dataset', 'file_index', 'channel', etc. (kept as-is)
    """
    df = df_snapshots.copy()

    # If no rows, just return as-is (nothing to compute)
    if df.empty:
        return df

    def _stats(sig: np.ndarray) -> dict:
        return {
            "hi_rms": rms(sig),
            "hi_kurtosis": kurtosis(sig),
            "hi_crest": crest_factor(sig),
            "sig_mean": mean(sig),
            "sig_var": variance(sig),
        }

    stats_series = df["signal"].apply(_stats)
    stats_df = pd.DataFrame(list(stats_series))

    # Attach stats as new columns
    for col in stats_df.columns:
        df[col] = stats_df[col]

    # Create a simple time index per (dataset, channel) based on file_index
    df = df.sort_values(["dataset", "channel", "file_index"]).reset_index(drop=True)
    df["t_index"] = (
        df.groupby(["dataset", "channel"])
        .cumcount()
        .astype(int)
    )

    return df


def smooth_and_normalize_hi(
    df_hi: pd.DataFrame,
    config: HIConfig,
) -> pd.DataFrame:
    """
    Take a DataFrame with raw HI columns and:
      - choose one HI as the primary index (rms / kurtosis / crest)
      - apply EWMA smoothing per (dataset, channel)
      - normalize to [0, 1] per (dataset, channel)

    Output columns:
      - 'hi_raw'        : chosen raw HI
      - 'hi_smooth'     : smoothed version
      - 'hi_norm'       : normalized to [0, 1]
    """
    df = df_hi.copy()

    if config.hi_source == "rms":
        src_col = "hi_rms"
    elif config.hi_source == "kurtosis":
        src_col = "hi_kurtosis"
    elif config.hi_source == "crest":
        src_col = "hi_crest"
    else:
        raise ValueError(f"Unknown hi_source: {config.hi_source}")

    if src_col not in df.columns:
        raise KeyError(
            f"Column '{src_col}' not found. Did you run compute_basic_features()?"
        )

    df["hi_raw"] = df[src_col].astype(float)

    # EWMA smoothing per trajectory
    def _smooth(group: pd.DataFrame) -> pd.Series:
        return group["hi_raw"].ewm(span=config.smoothing_span, adjust=False).mean()

    df = df.sort_values(list(config.group_cols) + ["t_index"])
    df["hi_smooth"] = (
        df.groupby(list(config.group_cols), group_keys=False)
        .apply(_smooth)
    )

    # Normalize to [0, 1] per group using hi_smooth
    def _normalize(group: pd.DataFrame) -> pd.Series:
        x = group["hi_smooth"].to_numpy()
        x_min = float(np.min(x))
        x_max = float(np.max(x))
        if x_max == x_min:
            return pd.Series(np.zeros_like(x), index=group.index)
        return pd.Series((x - x_min) / (x_max - x_min), index=group.index)

    df["hi_norm"] = (
        df.groupby(list(config.group_cols), group_keys=False)
        .apply(_normalize)
    )

    return df


def add_failure_flag(
    df_hi: pd.DataFrame,
    threshold: float = 0.9,
) -> pd.DataFrame:
    """
    Mark failure based on normalized HI.

    A snapshot is considered 'failed' if hi_norm >= threshold.

    Adds:
      - 'failed'           : bool
      - 'failure_snapshot' : first t_index where failure occurs (per dataset, channel)
    """
    df = df_hi.copy()
    if "hi_norm" not in df.columns:
        raise KeyError("Expected column 'hi_norm' before calling add_failure_flag().")

    df["failed"] = df["hi_norm"] >= threshold

    # First failure index per (dataset, channel)
    df["failure_snapshot"] = (
        df.where(df["failed"])
        .groupby(["dataset", "channel"])["t_index"]
        .transform("min")
    )

    return df

