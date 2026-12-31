from src.d3_dataset.prepare4 import *
from PIL import Image, ImageDraw
import hashlib

report = base / "reports"
report.mkdir(exist_ok=True)
rows = list(csv.DictReader((dataset / "manifest.csv").open(encoding="utf-8-sig")))
assert len(rows) == len({r["id"] for r in rows})
seen = {}
classes = collections.Counter()
for r in rows:
    p = dataset / r["split"]
    f = p / "images" / (r["id"] + ".jpg")
    d = hashlib.sha256(f.read_bytes()).hexdigest()
    assert seen.setdefault(d, r["split"]) == r["split"], f
    labs = (p / "labels" / (f.stem + ".txt")).read_text().splitlines()
    assert labs or r["class"] == "-1"
    for line in labs:
        c, x, y, w, h = map(float, line.split())
        assert (
            c == int(r["class"])
            and w > 0
            and h > 0
            and min(x - w / 2, y - h / 2) > -0.001
            and max(x + w / 2, y + h / 2) < 1.001
        )
        classes[r["split"], int(c)] += 1
print("checked", len(rows), classes)
for n in range(3):
    dst = Image.new("RGB", (900, 1200))
    for k in range(10):
        group = [
            r
            for r in rows
            if r["group"] == str(n * 10 + k) and r["annotation"] != "source"
        ]
        for j in range(5):
            r = group[round((len(group) - 1) * j / 4)]
            p = dataset / r["split"]
            im = Image.open(p / "images" / (r["id"] + ".jpg")).resize((180, 120))
            _, x, y, w, h = map(
                float, (p / "labels" / (r["id"] + ".txt")).read_text().split()
            )
            ImageDraw.Draw(im).rectangle(
                (
                    (x - w / 2) * 180,
                    (y - h / 2) * 120,
                    (x + w / 2) * 180,
                    (y + h / 2) * 120,
                ),
                outline="lime",
            )
            dst.paste(im, (j * 180, k * 120))
    dst.save(report / f"qa{n}.jpg", quality=92)
