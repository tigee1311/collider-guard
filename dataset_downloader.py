"""
Stream-download the CERN HIGGS dataset from the UCI Machine Learning Repository.

Instead of downloading the full 2.6 GB compressed file, this script opens an
HTTP stream, decompresses on-the-fly with zlib, extracts the first N rows,
and saves them as a lightweight CSV.  For 50 000 rows the actual download is
roughly 10-15 MB — takes seconds, not hours.

Usage:
    python dataset_downloader.py [--n-rows 50000]
"""

from __future__ import annotations

import argparse
import io
import pathlib
import sys
import time
import urllib.request
import zlib

DATA_DIR = pathlib.Path(__file__).resolve().parent / "data"
DATASET_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/00280/HIGGS.csv.gz"
DEST_PATH = DATA_DIR / "higgs_raw.csv"

COLUMN_NAMES = [
    "label",
    "lepton_pT",
    "lepton_eta",
    "lepton_phi",
    "missing_energy_mag",
    "missing_energy_phi",
    "jet_1_pt",
    "jet_1_eta",
    "jet_1_phi",
    "jet_1_b_tag",
    "jet_2_pt",
    "jet_2_eta",
    "jet_2_phi",
    "jet_2_b_tag",
    "jet_3_pt",
    "jet_3_eta",
    "jet_3_phi",
    "jet_3_b_tag",
    "jet_4_pt",
    "jet_4_eta",
    "jet_4_phi",
    "jet_4_b_tag",
    "m_jj",
    "m_jjj",
    "m_lv",
    "m_jlv",
    "m_bb",
    "m_wbb",
    "m_wwbb",
]


def stream_download(
    url: str = DATASET_URL,
    dest: pathlib.Path = DEST_PATH,
    n_rows: int = 50_000,
    chunk_size: int = 65_536,
) -> pathlib.Path:
    """Stream-decompress the gzipped CSV and save the first *n_rows* rows.

    Uses zlib with the gzip wrapper flag so we can decompress incrementally
    without ever materialising the full compressed file on disk.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)

    if dest.exists() and _row_count(dest) >= n_rows:
        print(f"Dataset already cached at {dest} (>= {n_rows:,} rows). Skipping.")
        return dest

    print(f"Streaming HIGGS data from:\n  {url}")
    print(f"Extracting first {n_rows:,} rows …\n")

    t0 = time.perf_counter()
    request = urllib.request.Request(url)
    response = urllib.request.urlopen(request)

    decompressor = zlib.decompressobj(zlib.MAX_WBITS | 16)
    buffer = b""
    rows: list[str] = []
    bytes_downloaded = 0

    try:
        while len(rows) < n_rows:
            chunk = response.read(chunk_size)
            if not chunk:
                break
            bytes_downloaded += len(chunk)

            decompressed = decompressor.decompress(chunk)
            buffer += decompressed

            while b"\n" in buffer:
                line, buffer = buffer.split(b"\n", 1)
                rows.append(line.decode("utf-8"))
                if len(rows) >= n_rows:
                    break

            pct = len(rows) / n_rows * 100
            mb = bytes_downloaded / 1e6
            sys.stdout.write(f"\r  {len(rows):,} / {n_rows:,} rows  ({pct:.0f}%)  [{mb:.1f} MB downloaded]")
            sys.stdout.flush()
    finally:
        response.close()

    elapsed = time.perf_counter() - t0
    print(f"\n\nStreamed {len(rows):,} rows in {elapsed:.1f}s  ({bytes_downloaded / 1e6:.1f} MB transferred)")

    header = ",".join(COLUMN_NAMES)
    with open(dest, "w") as f:
        f.write(header + "\n")
        f.write("\n".join(rows[:n_rows]) + "\n")

    print(f"Saved → {dest}")
    return dest


def _row_count(path: pathlib.Path) -> int:
    with open(path) as f:
        return sum(1 for _ in f) - 1  # subtract header


def main() -> None:
    parser = argparse.ArgumentParser(description="Stream-download HIGGS data from CERN/UCI")
    parser.add_argument("--n-rows", type=int, default=50_000)
    args = parser.parse_args()
    stream_download(n_rows=args.n_rows)


if __name__ == "__main__":
    main()
