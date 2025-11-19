# scripts/simulate_rul_gamma.py

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

from src.models.gamma_process import (
    GammaParams,
    compute_increments,
    fit_gamma_moments,
    simulate_ttf,
    simulate_rul_given_state,
)


def main() -> None:
    hi_path = PROJECT_ROOT / "data" / "processed" / "ims_hi_snapshots.parquet"
    print("Loading HI snapshots from:", hi_path)
    df_hi = pd.read_parquet(hi_path)
    print("Total snapshots:", len(df_hi))

    # Use hi_norm as the main degradation index
    df_incr = compute_increments(
        df_hi,
        hi_col="hi_norm",
        group_cols=("dataset", "channel"),
        t_col="t_index",
    )
    print("Total positive increments:", len(df_incr))

    # Fit global Gamma params (we already did this in fit_gamma_process.py,
    # but we re-run here for a self-contained script)
    df_params_global = fit_gamma_moments(df_incr, group_cols=None)
    c = float(df_params_global.loc[0, "c"])
    beta = float(df_params_global.loc[0, "beta"])
    params = GammaParams(c=c, beta=beta)
    print("\nGlobal Gamma parameters:")
    print(f"  c    = {c:.6f}")
    print(f"  beta = {beta:.6f}")
    print(f"  mean increment per step ≈ {c * beta:.6f}")
    print()

    # 1) Simulate unconditional TTF starting from H=0, threshold L=1 (since hi_norm ∈ [0,1])
    n_paths = 5000
    ttf_samples = simulate_ttf(params, L=1.0, n_paths=n_paths, dt=1.0)
    print(f"Simulated {n_paths} TTF samples (H0=0, L=1)")
    print(f"  mean TTF  ≈ {np.mean(ttf_samples):.2f} steps")
    print(f"  median TTF ≈ {np.median(ttf_samples):.2f} steps")
    print(f"  10th–90th percentile ≈ [{np.percentile(ttf_samples, 10):.2f}, "
          f"{np.percentile(ttf_samples, 90):.2f}] steps")
    print()

    # 2) Simulate RUL for a few health levels H0
    health_levels = [0.1, 0.3, 0.5, 0.7, 0.9]
    for H0 in health_levels:
        rul_samples = simulate_rul_given_state(
            params,
            H0=H0,
            L=1.0,
            n_paths=n_paths,
            dt=1.0,
        )
        print(f"RUL for H0={H0:.1f}:")
        print(f"  mean RUL  ≈ {np.mean(rul_samples):.2f} steps")
        print(f"  median RUL ≈ {np.median(rul_samples):.2f} steps")
        print(f"  10th–90th percentile ≈ [{np.percentile(rul_samples, 10):.2f}, "
              f"{np.percentile(rul_samples, 90):.2f}] steps")
        print()


if __name__ == "__main__":
    main()

