# Downloads the BSDS500 dataset (~70 MB) into data/, extracts it into
# data/bsds500/ and checks the official split sizes (train 200 / val 100 /
# test 200). Standard library only, so it runs before pip install.
#
#   python3 download_data.py                 download -> extract -> verify
#   python3 download_data.py --archive PATH  use a local archive copy
#   python3 download_data.py --force         redo everything
#
# Source: Berkeley Segmentation Data Set 500 (free for research use).

import argparse
import hashlib
import shutil
import tarfile
import urllib.request
from pathlib import Path

PROJ = Path(__file__).resolve().parent
DATA_DIR = PROJ / "data"
ARCHIVE_PATH = DATA_DIR / "BSR_bsds500.tgz"
TARGET_DIR = DATA_DIR / "bsds500"

DATA_URL = ("https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/"
            "grouping/BSR/BSR_bsds500.tgz")
EXPECTED_SIZE = 70_763_455
EXPECTED_SHA256 = "97e49d31764f3912f0c4122707d53062ac9e783ba0f095e447a4d53c1a41af8e"
SPLIT_SIZES = {"train": 200, "val": 100, "test": 200}


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def download(url, dest):
    # stream to a .part file first, rename when finished
    part = Path(str(dest) + ".part")
    print(f"[download] {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=60) as r, open(part, "wb") as out:
        total = int(r.headers.get("Content-Length") or 0)
        got, mark = 0, 5_000_000
        while True:
            block = r.read(1 << 20)
            if not block:
                break
            out.write(block)
            got += len(block)
            if got >= mark:                       # progress line every 5 MB
                pct = f" ({100 * got / total:.0f}%)" if total else ""
                print(f"[download]   {got / 1e6:7.1f} MB{pct}")
                mark += 5_000_000
    part.replace(dest)
    print(f"[download] done ({dest.stat().st_size / 1e6:.1f} MB)")


def verify_archive(path):
    size = path.stat().st_size
    print(f"[archive] size {size:,} bytes (expected {EXPECTED_SIZE:,})")
    if size < 10_000_000:
        raise RuntimeError(f"archive looks broken/too small: {path}")
    digest = _sha256(path)
    print(f"[archive] sha256 {digest}")
    if digest != EXPECTED_SHA256:
        print("[archive] WARNING: checksum differs from the official archive,"
              " continuing")
    with tarfile.open(path, "r:gz") as tar:
        tar.next()                                # must be a readable tar


def extract_archive(path, target=TARGET_DIR):
    print(f"[extract] {path} -> {target}")
    target.mkdir(parents=True, exist_ok=True)
    with tarfile.open(path, "r:gz") as tar:
        tar.extractall(target, filter="data")


def verify_dataset(target=TARGET_DIR):
    images = target / "BSR" / "BSDS500" / "data" / "images"
    gt = target / "BSR" / "BSDS500" / "data" / "groundTruth"
    ok = True
    for split, n_expected in SPLIT_SIZES.items():
        n_img = len(list((images / split).glob("*.jpg"))) \
            if (images / split).is_dir() else 0
        n_gt = len(list((gt / split).glob("*.mat"))) \
            if (gt / split).is_dir() else 0
        good = n_img == n_expected and n_gt == n_expected
        ok = ok and good
        print(f"  {split:5s}: {n_img:3d}/{n_expected} images, "
              f"{n_gt:3d}/{n_expected} GT  {'OK' if good else 'MISMATCH'}")
    print("[verify] dataset complete" if ok else "[verify] dataset INCOMPLETE")
    return ok


def ensure(force=False, archive=None, url=None):
    # idempotent: skips whatever is already done
    if not force and verify_dataset():
        print("[ensure] dataset already present in data/bsds500")
        return TARGET_DIR

    if archive:
        src = Path(archive).expanduser().resolve()
        if not src.is_file():
            raise FileNotFoundError(f"--archive not found: {src}")
        if src != ARCHIVE_PATH.resolve():
            print(f"[archive] copying {src} -> {ARCHIVE_PATH}")
            shutil.copyfile(src, ARCHIVE_PATH)
    elif force or not (ARCHIVE_PATH.exists()
                       and ARCHIVE_PATH.stat().st_size > 10_000_000):
        download(url or DATA_URL, ARCHIVE_PATH)

    verify_archive(ARCHIVE_PATH)
    extract_archive(ARCHIVE_PATH)
    if not verify_dataset():
        raise RuntimeError("wrong split sizes after extraction")
    print("[ensure] dataset ready: data/bsds500/BSR/BSDS500/")
    return TARGET_DIR


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="download + extract BSDS500 into data/")
    ap.add_argument("--force", action="store_true",
                    help="re-download even if data already exists")
    ap.add_argument("--archive", help="use a local BSR_bsds500.tgz copy")
    ap.add_argument("--url", help="override the download URL")
    args = ap.parse_args()
    ensure(force=args.force, archive=args.archive, url=args.url)
