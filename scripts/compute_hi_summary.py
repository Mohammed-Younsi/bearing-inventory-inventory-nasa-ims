# scripts/compute_hi_summary.py

from pathlib import Path
import sys

# Make project root importable
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_io.ims_reader import load_ims_dump
import src.features.hi_extraction as hi_extraction


def main() -> None:
    ims_root = PROJECT_ROOT / "data" / "raw" / "ims"

    print("Loading raw IMS snapshots from:", ims_root)
    df_raw = load_ims_dump(ims_root, dataset_name=None, max_files=None)
    print("Raw snapshots:", len(df_raw))

    # Compute basic HIs
    df_feats = hi_extraction.compute_basic_features(df_raw)
    print("Added basic HI features.")
    print(
        df_feats[
            ["dataset", "channel", "file_index", "t_index",
             "hi_rms", "hi_kurtosis", "hi_crest"]
        ].head()
    )
    print()

    # Smooth + normalize (using RMS as main HI for now)
    config = hi_extraction.HIConfig(hi_source="rms", smoothing_span=10)
    df_hi = hi_extraction.smooth_and_normalize_hi(df_feats, config=config)
    df_hi = hi_extraction.add_failure_flag(df_hi, threshold=0.9)

    # Show a quick summary
    print("HI columns preview:")
    print(
        df_hi[
            [
                "dataset",
                "channel",
                "t_index",
                "hi_raw",
                "hi_smooth",
                "hi_norm",
                "failed",
                "failure_snapshot",
            ]
        ].head()
    )
    print()

    # Save processed data
    out_dir = PROJECT_ROOT / "data" / "processed"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "ims_hi_snapshots.parquet"

    df_hi.to_parquet(out_path, index=False)
    print("Saved HI snapshot table to:", out_path)


if __name__ == "__main__":
    main()

