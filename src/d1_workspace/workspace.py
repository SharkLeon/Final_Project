"""Isolate new runs and archive or restore a single named experiment."""

from pathlib import Path
import shutil, datetime, zipfile, re

project = Path(__file__).resolve().parents[2]


def new_workspace(action):
    folder = (
        project
        / "experiments"
        / datetime.datetime.now().strftime(action + "-%Y%m%d-%H%M%S")
    )
    folder.mkdir(parents=True)
    print(folder, flush=True)
    work = folder / "work"
    work.mkdir()
    if action == "train":
        shutil.copy2(project / "work/base.pt", work)
        shutil.copytree(
            project / "datasets",
            folder / "datasets",
            ignore=shutil.ignore_patterns("*.cache"),
        )
    else:
        with zipfile.ZipFile(next((project / "raw").glob("*yolov8.zip"))) as z:
            z.extractall(work / "data")
        assert (work / "data/train/images").is_dir()
    return folder


def recycle(name, restore):
    if not re.fullmatch(r"(train|rebuild)-[0-9]{8}-[0-9]{6}", name or ""):
        raise ValueError("Specify --experiment NAME")
    a, b = project / "experiments", project / "archive"
    if restore:
        a, b = b, a
    b.mkdir(exist_ok=True)
    if (b / name).exists():
        raise FileExistsError(name)
    (a / name).rename(b / name)
