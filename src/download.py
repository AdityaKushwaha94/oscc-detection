"""
Download the public OSCC histopathology set into data/raw.

Source: Rahman et al., "Histopathological imaging database for oral cancer
analysis", Mendeley Data, DOI 10.17632/ftmp4cvtmb.2 (CC BY 4.0). 1224 H&E
images, 100x and 400x, from 230 patients.

Every file is verified against the sha256 published in the dataset record, so a
truncated or corrupted download cannot reach training. Re-running resumes.
"""
import argparse
import concurrent.futures
import hashlib
import json
import pathlib
import time
import urllib.request

DATASET_ID = "ftmp4cvtmb"
DATASET_VERSION = 2
API = f"https://data.mendeley.com/public-api/datasets/{DATASET_ID}"
HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; dataset-downloader)"}
EXPECTED_FILES = 1224
RETRIES = 4


def sha256_of(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fetch_json(url: str):
    request = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.load(response)


def fetch_file_list() -> list[dict]:
    """File entries of the pinned dataset version, one request per folder."""
    files: list[dict] = []
    for folder in fetch_json(f"{API}/folders/{DATASET_VERSION}"):
        files.extend(fetch_json(f"{API}/files?folder_id={folder['id']}&version={DATASET_VERSION}"))
    if len(files) != EXPECTED_FILES:
        raise RuntimeError(f"expected {EXPECTED_FILES} files in version {DATASET_VERSION}, got {len(files)}")
    return files


def fetch_file(entry: dict, out_dir: pathlib.Path) -> str:
    """Download one file, verify its hash. Returns 'cached' or 'downloaded'."""
    target = out_dir / entry["filename"]
    expected = entry["content_details"]["sha256_hash"]
    if target.exists() and sha256_of(target) == expected:
        return "cached"

    partial = target.with_suffix(target.suffix + ".part")
    request = urllib.request.Request(entry["content_details"]["download_url"], headers=HEADERS)
    last_error: Exception | None = None
    for attempt in range(RETRIES):
        try:
            with urllib.request.urlopen(request, timeout=120) as response, partial.open("wb") as handle:
                while chunk := response.read(1 << 20):
                    handle.write(chunk)
            actual = sha256_of(partial)
            if actual != expected:
                raise ValueError(f"sha256 mismatch for {entry['filename']}: {actual} != {expected}")
            partial.replace(target)
            return "downloaded"
        except Exception as error:  # network errors and hash mismatches both retry
            last_error = error
            time.sleep(2 ** attempt)
    raise RuntimeError(f"failed to download {entry['filename']}") from last_error


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument("--out", type=pathlib.Path, default=pathlib.Path("data/raw"))
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    files = fetch_file_list()
    print(f"{len(files)} files, {sum(f['size'] for f in files) / 1e9:.2f} GB -> {args.out}")

    counts = {"cached": 0, "downloaded": 0}
    with concurrent.futures.ThreadPoolExecutor(args.workers) as pool:
        futures = [pool.submit(fetch_file, entry, args.out) for entry in files]
        for done, future in enumerate(concurrent.futures.as_completed(futures), start=1):
            counts[future.result()] += 1
            if done % 100 == 0 or done == len(files):
                print(f"  {done}/{len(files)}")
    print(f"done: {counts['downloaded']} downloaded, {counts['cached']} already present, all hashes verified")


if __name__ == "__main__":
    main()
