"""Download the Foursquare TSMC2014 dataset (Yang et al., 2015) and extract the NYC file.

    python -m Data_Preprocessing.scripts.download_foursquare

Writes Data/Foursquare_NYC/raw/dataset_TSMC2014_NYC.txt. Both the zip and the extracted
file are checked against the SHA-256 of the copy used for the paper.
"""

import argparse
import hashlib
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path

from Utils.cli import get_project_root

URL = "http://www-public.imtbs-tsp.eu/~zhang_da/pub/dataset_tsmc2014.zip"
ZIP_SHA256 = "cbe3fdab373d24b09b5fc53509c8958c77ff72b6c1a68589ce337d4f9a80235b"
MEMBER = "dataset_tsmc2014/dataset_TSMC2014_NYC.txt"
NYC_SHA256 = "2f39ce698e5bff6683c74bec30c436cc022c160b0f3d73c5268b55491b2445f9"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    default_out = get_project_root() / "Data" / "Foursquare_NYC" / "raw"
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--zip",
        type=Path,
        help="Use an already downloaded dataset_tsmc2014.zip instead of downloading it",
    )
    parser.add_argument("--out-dir", type=Path, default=default_out)
    args = parser.parse_args()

    target = args.out_dir / "dataset_TSMC2014_NYC.txt"
    if target.exists() and sha256(target) == NYC_SHA256:
        print(f"{target} already present and verified.")
        return

    with tempfile.TemporaryDirectory() as tmp:
        zip_path = args.zip
        if zip_path is None:
            zip_path = Path(tmp) / "dataset_tsmc2014.zip"
            print(f"Downloading {URL} ...")
            urllib.request.urlretrieve(URL, zip_path)

        if sha256(zip_path) != ZIP_SHA256:
            raise SystemExit(
                f"SHA-256 mismatch for {zip_path}: not the expected dataset version."
            )

        args.out_dir.mkdir(parents=True, exist_ok=True)
        with (
            zipfile.ZipFile(zip_path) as zf,
            zf.open(MEMBER) as src,
            open(target, "wb") as dst,
        ):
            shutil.copyfileobj(src, dst)

    if sha256(target) != NYC_SHA256:
        raise SystemExit(f"SHA-256 mismatch for {target}.")
    print(f"Wrote and verified {target}")


if __name__ == "__main__":
    main()
