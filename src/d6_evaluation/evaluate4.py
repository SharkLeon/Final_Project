from src.d0_core.runtime import root, work
from src.d0_core.release4 import release
import torch, cv2, numpy as np
from ultralytics import YOLO
from pathlib import Path
import json, yaml, shutil, collections

base = root.parent
data = base / "datasets" / "fdm4"


def examples():
    groups = collections.defaultdict(list)
    target = root / "examples"
    for sub in ["images", "labels"]:
        (target / sub).mkdir(parents=True, exist_ok=True)
    for f in sorted((data / "test/labels").glob("*.txt")):
        t = f.read_text().strip()
        if t:
            groups[int(t[0])].append(f)
    for c, files in groups.items():
        for i, n in enumerate(np.linspace(len(files) - 1, 0, 12).astype(int)):
            f = files[n]
            for sub, ext in [("images", ".jpg"), ("labels", ".txt")]:
                shutil.copyfile(
                    data / "test" / sub / (f.stem + ext),
                    target / sub / (f"{c}_{i:02}_" + f.stem + ext),
                )


def evaluate(candidate=None):
    """Write candidate metrics separately to preserve the released report."""
    selected = candidate or release()
    checkpoint = root / "runs" / selected["run"] / "weights/best.pt"
    filename = "stage3.json" if candidate else "test4.json"
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    cfg = data / "data.yaml"
    config = yaml.safe_load(cfg.read_text())
    config["path"] = data.as_posix()
    cfg.write_text(yaml.safe_dump(config))
    model = YOLO(str(checkpoint))
    result = model.val(
        data=str(cfg),
        split="test",
        imgsz=selected["size"],
        rect=False,
        workers=0,
        batch=16,
        device=0 if torch.cuda.is_available() else "cpu",
        plots=False,
        project=str(root / "runs"),
        name="test4",
        exist_ok=True,
    )
    summary = {
        **selected,
        "images": len(list((data / "test/images").glob("*.jpg"))),
        "mean": list(map(float, result.mean_results())),
        "classes": [
            dict(
                name=model.names[i],
                n=int(result.nt_per_class[i]),
                metrics=list(map(float, result.class_result(i))),
            )
            for i in range(4)
        ],
    }
    (base / "reports").mkdir(exist_ok=True)
    (base / "reports" / filename).write_text(json.dumps(summary, indent=2))
    print(summary)


if __name__ == "__main__":
    from src.d5_training.select4 import rank

    examples()
    evaluate()
    if release()["run"] == "fullframe":
        shutil.copyfile(base / "reports/test4.json", base / "reports/stage3.json")
    else:
        evaluate(
            next(item for item in rank(root / "runs") if item["run"] == "fullframe")
        )
