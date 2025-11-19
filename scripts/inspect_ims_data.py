from pathlib import Path
import sys

# Add project root so we can import src.*
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_io.ims_reader import load_ims_dump


def main() -> None:
    ims_root = PROJECT_ROOT / "data" / "raw" / "ims"

    print("IMS root:", ims_root)
    print("Exists on disk? ->", ims_root.exists())
    print("Contents of ims/:")
    for p in ims_root.iterdir():
        print("  ", p.name)
    print()

    # dataset_name=None => use parent folder names (1st_test, 2nd_test, ...)
    df = load_ims_dump(ims_root, dataset_name=None, max_files=5)

    print(df.head())
    print()
    print(f"Loaded {len(df)} rows")
    if len(df):
        sig = df.iloc[0]["signal"]
        print("Example signal length:", len(sig))
        print("Example signal first 10 samples:", sig[:10])


if __name__ == "__main__":
    main()


