# src/data_io/ims_reader.py

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable, List, Optional

import numpy as np
import pandas as pd


# --- Small config helpers ------------------------------------------------- #

# Common timestamp patterns seen in IMS-bearing-style filenames
_TIMESTAMP_FORMATS = [
    "%Y.%m.%d.%H.%M.%S",  # e.g. 2003.10.22.12.06.24
    "%Y_%m_%d_%H_%M_%S",  # e.g. 2003_10_22_12_06_24 (just in case)
]


@dataclass
class IMSSnapshotMeta:
    """Metadata for a single IMS vibration snapshot file."""
    dataset: str
    file_path: Path
    file_name: str
    timestamp: Optional[datetime]
    file_index: int


# --- Core utilities -------------------------------------------------------- #


def parse_timestamp_from_name(name: str) -> Optional[datetime]:
    """
    Try to parse a datetime from a filename stem.
    Returns None if no known pattern matches.
    """
    stem = Path(name).stem
    for fmt in _TIMESTAMP_FORMATS:
        try:
            return datetime.strptime(stem, fmt)
        except ValueError:
            continue
    return None


def iter_ims_files(root: str | Path) -> Iterable[Path]:
    """
    Yield all candidate IMS data files under `root` in sorted order.

    We INCLUDE almost everything and only SKIP obvious non-data archives.
    """
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(f"IMS root directory does not exist: {root}")

    # Suffixes we definitely don't want to try to load with np.loadtxt
    disallowed_suffixes = {
        ".rar",
        ".zip",
        ".7z",
        ".gz",
        ".tar",
        ".bz2",
    }

    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        name = path.name
        if name.startswith("."):
            # Skip hidden / dotfiles like .DS_Store, ._*
            continue
        if path.suffix.lower() in disallowed_suffixes:
            continue
        yield path


def _load_single_file(
    path: Path,
    dataset_name: Optional[str],
    file_index: int,
) -> pd.DataFrame:
    """
    Load a single IMS ASCII file and return a DataFrame with
    one row per channel (bearing/sensor).

    Columns:
        - dataset: dataset label (e.g. '1st_test', '2nd_test')
        - file_path: absolute path to the file
        - file_name: filename
        - file_index: integer index in sorted order
        - timestamp: parsed from filename if possible, else NaT
        - channel: 1..n_channels
        - n_samples: number of time samples (should be 20480)
        - signal: np.ndarray of shape (n_samples,)
    """
    # Try to load whitespace-delimited ASCII data
    try:
        data = np.loadtxt(path)
    except UnicodeDecodeError as e:
        # Some weird/binary file slipped through; skip it
        print(f"[ims_reader] Skipping non-text file (Unicode error): {path} -> {e}")
        return pd.DataFrame()
    except ValueError as e:
        # Corrupted or unexpected format; skip it
        print(f"[ims_reader] Skipping file (ValueError) {path} -> {e}")
        return pd.DataFrame()

    # Ensure we always have shape (n_samples, n_channels)
    if data.ndim == 1:
        # Single column file → treat as one channel
        data = data[:, None]

    n_samples, n_channels = data.shape

    ts = parse_timestamp_from_name(path.name)
    if dataset_name is None:
        # Fallback: use parent directory name (e.g. '1st_test')
        dataset_name = path.parent.name

    rows: List[dict] = []
    for ch in range(n_channels):
        rows.append(
            {
                "dataset": dataset_name,
                "file_path": str(path.resolve()),
                "file_name": path.name,
                "file_index": file_index,
                "timestamp": ts,
                "channel": ch + 1,  # channels are 1-indexed
                "n_samples": int(n_samples),
                # store signal as float32 to save some RAM
                "signal": data[:, ch].astype(np.float32),
            }
        )

    return pd.DataFrame(rows)


def load_ims_dump(
    root: str | Path,
    dataset_name: Optional[str] = None,
    max_files: Optional[int] = None,
) -> pd.DataFrame:
    """
    Load an IMS bearing dataset from `root` into a snapshot-level DataFrame.

    Parameters
    ----------
    root:
        Directory containing IMS ASCII files (e.g. data/raw/ims/1st_test).

    dataset_name:
        Optional label for the dataset (e.g. 'Set1', '1st_test').
        If None, the immediate parent folder of each file is used.

    max_files:
        If not None, only the first `max_files` files (in sorted order)
        are loaded. This is handy to avoid loading the entire dataset
        in early experiments.

    Returns
    -------
    df : pandas.DataFrame
        One row per file-channel pair with columns:
            ['dataset', 'file_path', 'file_name', 'file_index',
             'timestamp', 'channel', 'n_samples', 'signal']
    """
    root = Path(root)
    files = list(iter_ims_files(root))

    if max_files is not None:
        files = files[: max_files]

    all_rows: List[pd.DataFrame] = []

    for idx, path in enumerate(files):
        df_one = _load_single_file(
            path=path,
            dataset_name=dataset_name,
            file_index=idx,
        )
        if df_one.empty:
            # file was skipped due to error
            continue
        all_rows.append(df_one)

    if not all_rows:
        # empty list → no data
        return pd.DataFrame(
            columns=[
                "dataset",
                "file_path",
                "file_name",
                "file_index",
                "timestamp",
                "channel",
                "n_samples",
                "signal",
            ]
        )

    df = pd.concat(all_rows, ignore_index=True)
    # Ensure timestamp is datetime64[ns] with NaT where missing
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df


# --- CLI entry point ------------------------------------------------------ #


def main() -> None:
    """
    Small CLI helper for quick inspection, usable as:

        python -m src.data_io.ims_reader data/raw/ims/1st_test --max-files 10
    """
    import argparse

    parser = argparse.ArgumentParser(description="Load IMS bearing data.")
    parser.add_argument(
        "root",
        type=str,
        help="Root directory of IMS files (e.g. data/raw/ims/1st_test)",
    )
    parser.add_argument(
        "--dataset-name",
        type=str,
        default=None,
        help="Optional dataset label (e.g. '1st_test'). "
        "If omitted, parent folder names are used.",
    )
    parser.add_argument(
        "--max-files",
        type=int,
        default=None,
        help="Max number of files to load (for quick tests).",
    )

    args = parser.parse_args()

    df = load_ims_dump(
        root=args.root,
        dataset_name=args.dataset_name,
        max_files=args.max_files,
    )

    print(df.head())
    print()
    print("Loaded rows:", len(df))
    if len(df):
        # show basic info about one signal
        first_row = df.iloc[0]
        sig = first_row["signal"]
        print("Example signal shape:", sig.shape)
        print("Example signal dtype:", sig.dtype)


if __name__ == "__main__":
    main()

