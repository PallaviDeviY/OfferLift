"""Download Criteo AI Lab's corrected uplift dataset into data/raw."""
from __future__ import annotations

import hashlib
import gzip
import shutil
import urllib.request
from pathlib import Path

URL = "https://huggingface.co/datasets/criteo/criteo-uplift/resolve/main/criteo-research-uplift-v2.1.csv.gz"
SHA256 = "2716e1bf0fd157a93b5bf86924d9088419dfbac2022c6cd90030220634f616dc"
DESTINATION = Path(__file__).resolve().parent / "data" / "raw" / "criteo-research-uplift-v2.1.csv.gz"


def main() -> None:
    DESTINATION.parent.mkdir(parents=True, exist_ok=True)
    partial = DESTINATION.with_suffix(DESTINATION.suffix + ".part")
    request = urllib.request.Request(URL, headers={"User-Agent": "OfferLift research project"})
    try:
        with urllib.request.urlopen(request, timeout=60) as response, partial.open("wb") as output:
            shutil.copyfileobj(response, output, length=1024 * 1024)
        digest = hashlib.sha256()
        with partial.open("rb") as downloaded:
            for block in iter(lambda: downloaded.read(1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != SHA256:
            raise ValueError("The downloaded file's SHA-256 does not match Criteo's corrected v2.1 release.")
        with gzip.open(partial, "rb") as archive:
            header = archive.readline().decode("utf-8-sig").strip().split(",")
        required = {"treatment", "conversion"}
        if not required.issubset(header):
            raise ValueError(f"Unexpected file header; missing {sorted(required - set(header))}.")
        partial.replace(DESTINATION)
    except Exception:
        partial.unlink(missing_ok=True)
        raise
    print(f"Saved corrected Criteo data to {DESTINATION}")
    print("Verified SHA-256 against the Criteo organization mirror; the file is excluded from version control.")


if __name__ == "__main__":
    main()
