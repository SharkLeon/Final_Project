from src.d0_core.runtime import root, work
import os
import json

base = root.parent


def metrics_file():
    filename = (
        "stage3.json" if os.getenv("PRINTGUARD_CANDIDATE") == "1" else "test4.json"
    )
    return base / "reports" / filename


def release():
    if os.getenv("PRINTGUARD_CANDIDATE") == "1":
        return json.loads(metrics_file().read_text(encoding="utf8"))
    cfg = base / "reports" / "model.json"
    return (
        json.loads(cfg.read_text(encoding="utf8"))
        if cfg.exists()
        else {"run": "fdm4", "size": 384}
    )


def weights():
    return root / "runs" / release()["run"] / "weights/best.pt"
