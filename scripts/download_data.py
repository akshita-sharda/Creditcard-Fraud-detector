"""Download the public credit-card fraud dataset into data/creditcard.csv.

The file is the well-known ULB / Worldline European card-transactions set
(284,807 transactions, 492 frauds, ODbL licence). It is ~150 MB, so it is
never committed to git.
"""
import sys
import urllib.request
from pathlib import Path

URL = "https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv"
DEST = Path(__file__).resolve().parents[1] / "data" / "creditcard.csv"


def main() -> int:
    if DEST.exists():
        print(f"already there: {DEST}")
        return 0
    DEST.parent.mkdir(parents=True, exist_ok=True)
    print(f"downloading to {DEST} ...")
    urllib.request.urlretrieve(URL, DEST)
    print(f"done, {DEST.stat().st_size / 1e6:.0f} MB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
