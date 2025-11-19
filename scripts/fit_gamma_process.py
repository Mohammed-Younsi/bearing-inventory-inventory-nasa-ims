# scripts/fit_gamma_process.py

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd

from src.models.gamma_process import (
    compute_increments,
    fit_gamma_moments,
)
# you already have the HI pipeline, so we just read the processed file


def main() -> None:
    hi_path = PROJECT_ROOT / "data" / "processed" / "ims_hi_snapshots.parquet"
    if not hi_path.exists():
        raise FileNotFoundError(f"Processed HI file not found: {hi_path}")

    print("Loading HI snapshots from:", hi_path)
    df_hi = pd.read_parquet(hi_path)
    print("Total snapshots:", len(df_hi))

    # Use hi_norm as degradation index
    df_incr = compute_increments(
        df_hi,
        hi_col="hi_norm",
        group_cols=("dataset", "channel"),
        t_col="t_index",
    )
    print("Total positive increments:", len(df_incr))
    print(df_incr.head())
    print()

    # Global fit
    df_params_global = fit_gamma_moments(df_incr, group_cols=None)
    print("Global Gamma parameters (all channels):")
    print(df_params_global)
    print()

    # Per (dataset, channel) fit
    df_params_by_channel = fit_gamma_moments(df_incr, group_cols=("dataset", "channel"))
    print("Gamma parameters by (dataset, channel):")
    print(df_params_by_channel.head())
    print(f"... ({len(df_params_by_channel)} rows total)")
    print()


if __name__ == "__main__":
    main()

