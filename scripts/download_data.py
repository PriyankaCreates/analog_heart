"""Download PTB-XL 1.0.3 (100 Hz records only, ~0.5 GB) from PhysioNet's open-data
mirror on AWS (s3://physionet-open), verify SHA-256 checksums, and build the cache.

    python scripts/download_data.py              # all folds -> data/ptb-xl/ and data/ptbxl_100hz_all.npz
    python scripts/download_data.py --folds 9 10 # validation + test folds only (~4,400 files), for the demo
"""
import _common  # noqa: F401
import argparse
import hashlib
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from analogheart.data import PHYSIONET_S3, build_cache, data_dir

META = ["ptbxl_database.csv", "scp_statements.csv", "SHA256SUMS.txt", "LICENSE.txt"]


def fetch(rel, dest, sums):
    out = dest / rel
    if out.exists() and (rel not in sums or hashlib.sha256(out.read_bytes()).hexdigest() == sums[rel]):
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(4):
        try:
            with urllib.request.urlopen(f"{PHYSIONET_S3}/{rel}", timeout=60) as r:
                data = r.read()
            if rel in sums and hashlib.sha256(data).hexdigest() != sums[rel]:
                raise IOError(f"checksum mismatch for {rel}")
            out.write_bytes(data)
            return
        except Exception:
            if attempt == 3:
                raise
            time.sleep(2 * (attempt + 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--folds", type=int, nargs="*", default=None, help="only these PTB-XL folds (1-10)")
    a = ap.parse_args()
    dest = data_dir() / "ptb-xl"
    dest.mkdir(parents=True, exist_ok=True)
    for f in META:
        fetch(f, dest, {})
    sums = {}
    for line in (dest / "SHA256SUMS.txt").read_text().splitlines():
        h, rel = line.split()
        sums[rel] = h
    files = [rel for rel in sums if rel.startswith("records100/")]
    if a.folds:
        import pandas as pd

        db = pd.read_csv(dest / "ptbxl_database.csv")
        keep = set(db.loc[db.strat_fold.isin(a.folds), "filename_lr"])
        files = [rel for rel in files if rel.rsplit(".", 1)[0] in keep]
    print(f"downloading {len(files)} files ...", flush=True)
    with ThreadPoolExecutor(a.workers) as ex:
        for i, _ in enumerate(ex.map(lambda r: fetch(r, dest, sums), files)):
            if i % 2000 == 0:
                print(f"  {i}/{len(files)}", flush=True)
    print("building cache ...", flush=True)
    print(build_cache(dest, data_dir() / "ptbxl_100hz_all.npz"))


if __name__ == "__main__":
    main()
