"""
Audit the raw download and build the train/val/test splits.

1. Audit. Find images that are the same picture: byte-identical, re-saved,
   rotated or mirrored, or re-shot at another exposure. The same picture under
   both labels is dropped entirely (nobody can say which label is right). The
   same picture twice under one label keeps a single copy.
2. Split what is left 70/15/15, two ways, each stratified by label and
   magnification:
     blocked  contiguous by file number. Neighbouring files look like the same
              slide, so this keeps a slide on one side of the split.
     random   seeded shuffle, the protocol most papers on this dataset use.
3. Link the images into data/<protocol>/<split>/<class>/.

The result is committed as splits/manifest.csv. By default this script reuses
it, after checking every file's sha256, so everyone trains and tests on exactly
the same images. --rebuild recomputes it from the raw images.
"""
import argparse
import csv
import hashlib
import pathlib
import random
import re
import shutil

import numpy as np
from PIL import Image

NAME_PATTERN = re.compile(r"(Normal|OSCC)_(100x|400x)_(\d+)\.jpg")
CLASS_DIRS = {"Normal": "normal", "OSCC": "oscc"}
SPLITS = ("train", "val", "test")
PROTOCOLS = ("blocked", "random")
FRACTIONS = {"val": 0.15, "test": 0.15}   # train takes the rest
SEED = 42

HASH_BITS = 256
MAX_HASH_DISTANCE = 16      # of 256 bits. Measured gap on this dataset: 4, then 59.
MIN_THUMB_CORRELATION = 0.95   # measured gap: 0.973, then 0.939 (a different field)
DIHEDRAL = (None, Image.Transpose.ROTATE_90, Image.Transpose.ROTATE_180, Image.Transpose.ROTATE_270,
            Image.Transpose.FLIP_LEFT_RIGHT, Image.Transpose.FLIP_TOP_BOTTOM,
            Image.Transpose.TRANSPOSE, Image.Transpose.TRANSVERSE)

MANIFEST_FIELDS = ("filename", "sha256", "label", "magnification", "index", *PROTOCOLS)
EXCLUDED_FIELDS = ("filename", "sha256", "reason", "same_image_as")


def parse_name(filename: str) -> tuple[str, str, int]:
    """'OSCC_400x_12.jpg' -> ('oscc', '400x', 12)."""
    match = NAME_PATTERN.fullmatch(filename)
    if not match:
        raise ValueError(f"unexpected file name: {filename}")
    return CLASS_DIRS[match[1]], match[2], int(match[3])


def sha256_of(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _dhash(gray: Image.Image) -> np.ndarray:
    pixels = np.asarray(gray.resize((17, 16), Image.Resampling.LANCZOS), dtype=np.float32)
    return (pixels[:, 1:] > pixels[:, :-1]).ravel()


def signature(path: pathlib.Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Difference hashes of the 8 rotations and mirrors, a normalised colour thumbnail, the mean colour."""
    with Image.open(path) as image:
        image.draft("RGB", (256, 256))
        rgb = image.convert("RGB")
    gray = rgb.convert("L")
    hashes = np.stack([_dhash(gray if op is None else gray.transpose(op)) for op in DIHEDRAL])
    thumb = np.asarray(rgb.resize((32, 32), Image.Resampling.LANCZOS), dtype=np.float32).ravel()
    thumb -= thumb.mean()
    thumb /= np.linalg.norm(thumb) + 1e-8
    colour = np.asarray(rgb.resize((1, 1), Image.Resampling.BOX), dtype=np.float32).ravel()
    return hashes, thumb, colour


def duplicate_groups(names: list[str], hashes: np.ndarray, thumbs: np.ndarray) -> list[list[str]]:
    """
    Groups of files that show the same picture.

    hashes: (n, 8, HASH_BITS) booleans. thumbs: (n, d) unit vectors.
    Two files match when any rotation or mirror of one hashes within
    MAX_HASH_DISTANCE of the other, or their thumbnails correlate above
    MIN_THUMB_CORRELATION.
    """
    count = len(names)
    base = hashes[:, 0, :].astype(np.float32)
    same = thumbs @ thumbs.T >= MIN_THUMB_CORRELATION
    for variant in range(hashes.shape[1]):
        other = hashes[:, variant, :].astype(np.float32)
        distance = base @ (1 - other).T + (1 - base) @ other.T
        same |= distance <= MAX_HASH_DISTANCE
    same |= same.T

    parent = list(range(count))

    def find(node: int) -> int:
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    for left, right in zip(*np.nonzero(np.triu(same, 1)), strict=True):
        parent[find(int(left))] = find(int(right))

    groups: dict[int, list[str]] = {}
    for position, name in enumerate(names):
        groups.setdefault(find(position), []).append(name)
    return sorted(sorted(group, key=_sort_key) for group in groups.values() if len(group) > 1)


def _sort_key(filename: str) -> tuple[str, str, int]:
    return parse_name(filename)


def resolve_duplicates(groups: list[list[str]]) -> dict[str, tuple[str, str]]:
    """
    Decide what to drop. Returns {filename: (reason, same_image_as)}.

    A group that spans both labels is dropped whole. Otherwise the first file
    stays and the rest go.
    """
    dropped: dict[str, tuple[str, str]] = {}
    for group in groups:
        labels = {parse_name(name)[0] for name in group}
        if len(labels) > 1:
            for name in group:
                others = " ".join(other for other in group if other != name)
                dropped[name] = ("conflicting_label", others)
        else:
            for name in group[1:]:
                dropped[name] = ("duplicate", group[0])
    return dropped


def adjacency_evidence(names: list[str], colours: np.ndarray) -> dict[tuple[str, str], tuple[float, float]]:
    """
    Why the blocked protocol exists. Per label and magnification: the median
    mean-colour distance between files with consecutive numbers, and between
    random pairs. Stain colour is a property of the slide, so consecutive files
    sitting much closer than random pairs means file order follows the slides.
    """
    position = {name: row for row, name in enumerate(names)}
    rng = np.random.default_rng(SEED)
    evidence = {}
    for stratum, members in _strata(names).items():
        rows = np.array([position[name] for name in members])
        numbers = [parse_name(name)[2] for name in members]
        consecutive = [float(np.linalg.norm(colours[a] - colours[b]))
                       for a, b, i, j in zip(rows, rows[1:], numbers, numbers[1:], strict=False) if j == i + 1]
        left, right = rng.choice(rows, 4000), rng.choice(rows, 4000)
        apart = np.linalg.norm(colours[left] - colours[right], axis=1)[left != right]
        evidence[stratum] = (float(np.median(consecutive)), float(np.median(apart)))
    return evidence


def _split_sizes(count: int) -> dict[str, int]:
    sizes = {split: round(count * fraction) for split, fraction in FRACTIONS.items()}
    sizes["train"] = count - sum(sizes.values())
    return sizes


def _strata(names: list[str]) -> dict[tuple[str, str], list[str]]:
    strata: dict[tuple[str, str], list[str]] = {}
    for name in sorted(names, key=_sort_key):
        label, magnification, _ = parse_name(name)
        strata.setdefault((label, magnification), []).append(name)
    return strata


def assign_blocked(names: list[str]) -> dict[str, str]:
    """Within each label and magnification: lowest file numbers train, then val, then test."""
    assignment: dict[str, str] = {}
    for members in _strata(names).values():
        sizes = _split_sizes(len(members))
        cursor = 0
        for split in SPLITS:
            for name in members[cursor:cursor + sizes[split]]:
                assignment[name] = split
            cursor += sizes[split]
    return assignment


def assign_random(names: list[str], seed: int = SEED) -> dict[str, str]:
    """Within each label and magnification: seeded shuffle, then the same 70/15/15 cut."""
    assignment: dict[str, str] = {}
    rng = random.Random(seed)
    for members in _strata(names).values():
        shuffled = members[:]
        rng.shuffle(shuffled)
        sizes = _split_sizes(len(shuffled))
        cursor = 0
        for split in SPLITS:
            for name in shuffled[cursor:cursor + sizes[split]]:
                assignment[name] = split
            cursor += sizes[split]
    return assignment


def build_manifest(raw: pathlib.Path) -> tuple[list[dict], list[dict]]:
    """Audit the raw folder and assign both protocols. Returns (manifest rows, excluded rows)."""
    paths = sorted(raw.glob("*.jpg"), key=lambda path: _sort_key(path.name))
    if not paths:
        raise FileNotFoundError(f"no images in {raw}; run src/download.py first")
    names = [path.name for path in paths]
    print(f"auditing {len(names)} images")
    signatures = [signature(path) for path in paths]
    hashes = np.stack([item[0] for item in signatures])
    thumbs = np.stack([item[1] for item in signatures])
    colours = np.stack([item[2] for item in signatures])
    digests = {path.name: sha256_of(path) for path in paths}

    print("median mean-colour distance, consecutive file numbers vs random pairs:")
    for (label, magnification), (near, far) in adjacency_evidence(names, colours).items():
        print(f"  {label:6s} {magnification}  consecutive {near:5.1f}  random {far:5.1f}  ratio {far / near:.1f}x")

    dropped = resolve_duplicates(duplicate_groups(names, hashes, thumbs))
    kept = [name for name in names if name not in dropped]
    blocked = assign_blocked(kept)
    shuffled = assign_random(kept)

    manifest = []
    for name in kept:
        label, magnification, index = parse_name(name)
        manifest.append({"filename": name, "sha256": digests[name], "label": label,
                         "magnification": magnification, "index": index,
                         "blocked": blocked[name], "random": shuffled[name]})
    excluded = [{"filename": name, "sha256": digests[name], "reason": reason, "same_image_as": partner}
                for name, (reason, partner) in sorted(dropped.items(), key=lambda item: _sort_key(item[0]))]
    return manifest, excluded


def write_csv(path: pathlib.Path, fields: tuple[str, ...], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path: pathlib.Path) -> list[dict]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def materialize(manifest: list[dict], raw: pathlib.Path, out: pathlib.Path) -> None:
    """Link every manifest image into out/<protocol>/<split>/<class>/, after a sha256 check."""
    for row in manifest:
        source = raw / row["filename"]
        if not source.exists():
            raise FileNotFoundError(f"{source} is in the manifest but not on disk")
        if sha256_of(source) != row["sha256"]:
            raise ValueError(f"{source} does not match the manifest sha256; re-download it")

    for protocol in PROTOCOLS:
        root = out / protocol
        if root.exists():
            shutil.rmtree(root)
        for row in manifest:
            target = root / row[protocol] / row["label"] / row["filename"]
            target.parent.mkdir(parents=True, exist_ok=True)
            source = (raw / row["filename"]).resolve()
            try:
                target.symlink_to(source)
            except OSError:   # filesystems without symlink rights
                shutil.copy2(source, target)


def summarize(manifest: list[dict], excluded: list[dict]) -> None:
    reasons = {}
    for row in excluded:
        reasons[row["reason"]] = reasons.get(row["reason"], 0) + 1
    print(f"kept {len(manifest)} images, dropped {len(excluded)}: {reasons}")
    for protocol in PROTOCOLS:
        print(f"{protocol}:")
        for split in SPLITS:
            rows = [row for row in manifest if row[protocol] == split]
            normal = sum(row["label"] == "normal" for row in rows)
            print(f"  {split:5s} {len(rows):4d} images  normal {normal:3d}  oscc {len(rows) - normal:3d}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit the raw images and build the train/val/test splits.")
    parser.add_argument("--raw", type=pathlib.Path, default=pathlib.Path("data/raw"))
    parser.add_argument("--out", type=pathlib.Path, default=pathlib.Path("data"))
    parser.add_argument("--splits", type=pathlib.Path, default=pathlib.Path("splits"))
    parser.add_argument("--rebuild", action="store_true",
                        help="recompute the manifest from the raw images instead of reusing the committed one")
    args = parser.parse_args()

    manifest_path = args.splits / "manifest.csv"
    excluded_path = args.splits / "excluded.csv"
    if args.rebuild or not manifest_path.exists():
        manifest, excluded = build_manifest(args.raw)
        write_csv(manifest_path, MANIFEST_FIELDS, manifest)
        write_csv(excluded_path, EXCLUDED_FIELDS, excluded)
        print(f"wrote {manifest_path} and {excluded_path}")
    else:
        manifest, excluded = read_csv(manifest_path), read_csv(excluded_path)
        print(f"using committed {manifest_path}")

    summarize(manifest, excluded)
    materialize(manifest, args.raw, args.out)
    print(f"linked images into {args.out}/{{{','.join(PROTOCOLS)}}}/{{{','.join(SPLITS)}}}/")


if __name__ == "__main__":
    main()
