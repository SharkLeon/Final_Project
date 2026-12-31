"""Keyframe interpolation. Coordinates in a 180 x 120 reference view."""

from src.d2_conversion.thumb import paths, out, base, work, one
from pathlib import Path
import collections, random, csv, yaml, shutil
from src.d2_conversion.boxes import parse_box

# Start, split, left, right, first top, first bottom, last top, last bottom
segments = [
    (0, "train", 30, 133, 87, 102, 78, 95),
    (77, "train", 43, 123, 88, 102, 84, 101),
    (172, "valid", 29, 110, 84, 99, 78, 97),
    (226, "train", 33, 157, 78, 96, 63, 86),
    (302, "test", 29, 139, 77, 96, 72, 92),
    (364, "train", 56, 125, 82, 93, 36, 91),
    (388, "train", 41, 123, 88, 101, 0, 97),
    (444, "test", 30, 99, 89, 101, 45, 98),
    (498, "train", 26, 106, 72, 91, 1, 85),
    (540, "valid", 61, 115, 92, 103, 31, 99),
    (577, "train", 42, 138, 87, 96, 9, 92),
    (624, "train", 48, 149, 85, 96, 0, 94),
    (712, "valid", 53, 139, 86, 98, 24, 98),
    (772, "test", 54, 128, 82, 101, 10, 99),
    (811, "train", 51, 134, 92, 104, 91, 104),
    (814, "train", 51, 134, 92, 104, 91, 104),
    (823, "train", 50, 133, 89, 103, 87, 103),
    (899, "valid", 51, 133, 87, 102, 87, 102),
    (984, "train", 18, 150, 97, 113, 87, 104),
    (1007, "train", 19, 148, 95, 110, 95, 110),
    (1065, "train", 31, 132, 95, 111, 94, 111),
    (1139, "train", 34, 129, 91, 107, 91, 107),
    (1153, "train", 9, 154, 94, 109, 93, 109),
    (1196, "test", 37, 128, 91, 106, 91, 106),
    (1199, "test", 36, 129, 94, 108, 94, 108),
    (1233, "test", 21, 166, 91, 107, 91, 107),
    (1271, "train", 39, 148, 88, 103, 88, 103),
    (1292, "train", 41, 144, 88, 103, 88, 103),
    (1310, "valid", 47, 141, 88, 104, 88, 104),
    (1333, "train", 61, 125, 88, 103, 88, 103),
]
dataset = base / "datasets" / "fdm4"
names = ["Spaghetti", "Layer_shift", "Stringing", "Warping"]


def build():
    assert len(paths) == 1349
    rows = []
    ids = collections.defaultdict(list)
    for split in ["train", "valid", "test"]:
        for sub in ["images", "labels"]:
            (dataset / split / sub).mkdir(exist_ok=True, parents=True)
    for k, (a, s, x, r, t, b, u, v) in enumerate(segments):
        stop = segments[k + 1][0] if k + 1 < len(segments) else len(paths)
        for i in range(a, stop):
            cls = ["", "Layer_shifting", "Stringing", "Warping"].index(
                paths[i].parent.name
            )
            ratio = (i - a) / max(1, stop - a - 1)
            y = t + (u - t) * ratio
            z = b + (v - b) * ratio
            stem = f"job{k:02}_{i:04}"
            f = dataset / s / "images" / (stem + ".jpg")
            shutil.copyfile(one((i, paths[i])), f)
            (dataset / s / "labels" / (stem + ".txt")).write_text(
                f"{cls} {(x + r) / 360:.6f} {(y + z) / 240:.6f} {(r - x) / 180:.6f} {(z - y) / 120:.6f}\n"
            )
            rows.append(
                [
                    stem,
                    s,
                    cls,
                    paths[i].name,
                    "keyframe" if i in (a, stop - 1) else "interpolated",
                    k,
                ]
            )
            ids[s].append(f)
    # Preserve original test partition, reject cross-split name groups and exact duplicates.
    import hashlib

    seen = set()
    owners = {}
    rng = random.Random(42)
    for s in ("test", "valid", "train"):
        files = sorted((work / "data" / s / "images").glob("*.jpg"))
        rng.shuffle(files)
        counts = collections.Counter()
        for f in files:
            key = f.name.split(".rf.")[0]
            if owners.setdefault(key, s) != s or counts[key] >= (
                2 if s == "train" else 1
            ):
                continue
            blob = f.read_bytes()
            digest = hashlib.sha256(blob).hexdigest()
            if digest in seen:
                continue
            labels = []
            for line in (
                (f.parent.parent / "labels" / (f.stem + ".txt"))
                .read_text()
                .splitlines()
            ):
                _, x, y, w, h = parse_box(line)
                if (
                    min(w, h) > 0
                    and min(x - w / 2, y - h / 2) >= -0.001
                    and max(x + w / 2, y + h / 2) <= 1.001
                ):
                    labels.append(f"0 {x} {y} {w} {h}")
            if (
                not labels
                and (f.parent.parent / "labels" / (f.stem + ".txt")).stat().st_size > 2
            ):
                continue
            counts[key] += 1
            seen.add(digest)
            stem = "rf_" + digest[:20]
            dest = dataset / s / "images" / (stem + ".jpg")
            dest.write_bytes(blob)
            (dataset / s / "labels" / (stem + ".txt")).write_text("\n".join(labels))
            rows.append([stem, s, 0 if labels else -1, f.name, "source", key])
            ids[s].append(dest)
    with (dataset / "manifest.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["id", "split", "class", "source", "annotation", "group"])
        w.writerows(rows)
    print(collections.Counter((r[1], r[2]) for r in rows))
    return config()


def config():
    cfg = dataset / "data.yaml"
    cfg.write_text(
        yaml.safe_dump(
            dict(
                path=dataset.as_posix(),
                train="train/images",
                val="valid/images",
                test="test/images",
                names=names,
            )
        )
    )
    return cfg


if __name__ == "__main__":
    build()
