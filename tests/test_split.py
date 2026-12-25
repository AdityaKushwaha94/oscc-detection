import collections
import pathlib

import numpy as np
import pytest

import data
import split

SPLITS_DIR = pathlib.Path(__file__).resolve().parents[1] / "splits"


def test_parse_name():
    assert split.parse_name("OSCC_400x_12.jpg") == ("oscc", "400x", 12)
    assert split.parse_name("Normal_100x_7.jpg") == ("normal", "100x", 7)
    with pytest.raises(ValueError):
        split.parse_name("slide.jpg")


def test_class_folders_match_the_loader():
    assert tuple(sorted(split.CLASS_DIRS.values())) == data.CLASSES


def _fake_signatures(count, seed=0):
    rng = np.random.default_rng(seed)
    hashes = rng.random((count, 8, split.HASH_BITS)) > 0.5
    thumbs = rng.normal(size=(count, 64)).astype(np.float32)
    thumbs /= np.linalg.norm(thumbs, axis=1, keepdims=True)
    return hashes, thumbs


def test_duplicate_groups_finds_identical_rotated_and_reshot_copies():
    names = [f"OSCC_100x_{i}.jpg" for i in range(1, 7)] + ["Normal_100x_1.jpg"]
    hashes, thumbs = _fake_signatures(len(names))
    hashes[1] = hashes[0]                 # 2 is a byte-level copy of 1
    hashes[3, 5] = hashes[2, 0]           # 4 is a mirrored copy of 3
    thumbs[6] = thumbs[4]                 # Normal 1 is a re-shot of OSCC 5
    groups = split.duplicate_groups(names, hashes, thumbs)
    assert groups == [["Normal_100x_1.jpg", "OSCC_100x_5.jpg"],
                      ["OSCC_100x_1.jpg", "OSCC_100x_2.jpg"],
                      ["OSCC_100x_3.jpg", "OSCC_100x_4.jpg"]]


def test_resolve_duplicates_drops_conflicts_whole_and_keeps_one_plain_copy():
    dropped = split.resolve_duplicates([["Normal_100x_1.jpg", "OSCC_100x_5.jpg"],
                                        ["OSCC_100x_1.jpg", "OSCC_100x_2.jpg"]])
    assert dropped == {
        "Normal_100x_1.jpg": ("conflicting_label", "OSCC_100x_5.jpg"),
        "OSCC_100x_5.jpg": ("conflicting_label", "Normal_100x_1.jpg"),
        "OSCC_100x_2.jpg": ("duplicate", "OSCC_100x_1.jpg"),
    }


def test_adjacency_evidence_separates_slide_ordered_files_from_random_pairs():
    names = [f"OSCC_100x_{i}.jpg" for i in range(1, 201)]
    rng = np.random.default_rng(0)
    slide_colour = np.repeat(rng.uniform(0, 255, (20, 3)), 10, axis=0)   # 20 slides, 10 files each
    colours = (slide_colour + rng.normal(0, 2, slide_colour.shape)).astype(np.float32)
    near, far = split.adjacency_evidence(names, colours)[("oscc", "100x")]
    assert near * 5 < far


def _names():
    return ([f"Normal_100x_{i}.jpg" for i in range(1, 41)] + [f"OSCC_100x_{i}.jpg" for i in range(1, 101)]
            + [f"Normal_400x_{i}.jpg" for i in range(1, 61)] + [f"OSCC_400x_{i}.jpg" for i in range(1, 201)])


@pytest.mark.parametrize("assign", [split.assign_blocked, split.assign_random])
def test_both_protocols_are_stratified_70_15_15(assign):
    names = _names()
    assignment = assign(names)
    assert set(assignment) == set(names)
    for prefix, total in (("Normal_100x", 40), ("OSCC_100x", 100), ("Normal_400x", 60), ("OSCC_400x", 200)):
        counts = collections.Counter(s for name, s in assignment.items() if name.startswith(prefix))
        assert counts == {"train": round(total * 0.7), "val": round(total * 0.15), "test": round(total * 0.15)}


def test_blocked_keeps_file_numbers_contiguous():
    assignment = split.assign_blocked(_names())
    order = [assignment[f"OSCC_400x_{i}.jpg"] for i in range(1, 201)]
    assert order == ["train"] * 140 + ["val"] * 30 + ["test"] * 30


def test_random_is_seeded_and_not_contiguous():
    names = _names()
    assert split.assign_random(names, seed=1) == split.assign_random(names, seed=1)
    assert split.assign_random(names, seed=1) != split.assign_random(names, seed=2)
    assert split.assign_random(names) != split.assign_blocked(names)


def test_committed_manifest_is_consistent():
    manifest = split.read_csv(SPLITS_DIR / "manifest.csv")
    excluded = split.read_csv(SPLITS_DIR / "excluded.csv")
    names = [row["filename"] for row in manifest]
    assert len(names) == len(set(names))
    assert len({row["sha256"] for row in manifest}) == len(manifest), "a byte-identical file is listed twice"
    assert not set(names) & {row["filename"] for row in excluded}
    assert len(manifest) + len(excluded) == 1224
    for row in manifest:
        assert (row["label"], row["magnification"], int(row["index"])) == split.parse_name(row["filename"])
        assert row["blocked"] in split.SPLITS and row["random"] in split.SPLITS
    # the committed split is exactly what the code produces
    assert {row["filename"]: row["blocked"] for row in manifest} == split.assign_blocked(names)
    assert {row["filename"]: row["random"] for row in manifest} == split.assign_random(names)
    for protocol in split.PROTOCOLS:
        for name in split.SPLITS:
            labels = {row["label"] for row in manifest if row[protocol] == name}
            assert labels == {"normal", "oscc"}


def test_excluded_conflicts_come_in_cross_label_pairs():
    excluded = {row["filename"]: row for row in split.read_csv(SPLITS_DIR / "excluded.csv")}
    conflicts = [row for row in excluded.values() if row["reason"] == "conflicting_label"]
    assert conflicts
    for row in conflicts:
        partner = excluded[row["same_image_as"]]
        assert partner["same_image_as"] == row["filename"]
        assert split.parse_name(partner["filename"])[0] != split.parse_name(row["filename"])[0]


def test_materialize_links_images_and_rejects_a_changed_file(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    names = ["Normal_100x_1.jpg", "OSCC_100x_1.jpg"]
    manifest = []
    for name in names:
        (raw / name).write_bytes(name.encode())
        label, magnification, index = split.parse_name(name)
        manifest.append({"filename": name, "sha256": split.sha256_of(raw / name), "label": label,
                         "magnification": magnification, "index": index, "blocked": "train", "random": "test"})
    split.materialize(manifest, raw, tmp_path / "data")
    assert (tmp_path / "data/blocked/train/oscc/OSCC_100x_1.jpg").read_bytes() == b"OSCC_100x_1.jpg"
    assert (tmp_path / "data/random/test/normal/Normal_100x_1.jpg").exists()

    (raw / names[0]).write_bytes(b"tampered")
    with pytest.raises(ValueError, match="sha256"):
        split.materialize(manifest, raw, tmp_path / "data")
