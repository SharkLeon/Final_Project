from pathlib import Path
import os, sys

project = Path(__file__).resolve().parents[2]
base_dir = Path(os.environ.get("PRINTGUARD_WORKSPACE", project))
root = base_dir / "artifacts"
work = base_dir / "work"
work.mkdir(exist_ok=True, parents=True)
os.environ["YOLO_CONFIG_DIR"] = str(work / "config")
os.environ["YOLO_OFFLINE"] = "true"
os.environ["MKL_THREADING_LAYER"] = "SEQUENTIAL"
