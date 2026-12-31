from src.d3_dataset.prepare4 import config, work
from src.d0_core.runtime import root
import numpy, torch, cv2
from ultralytics import YOLO

if __name__ == "__main__":
    if (root / "runs/fdm4").exists():
        raise FileExistsError("Use main.py train to create a fresh experiment")
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    YOLO(str(work / "base.pt")).train(
        data=str(config()),
        epochs=18,
        batch=24,
        imgsz=384,
        workers=0,
        cache="ram",
        device=0 if torch.cuda.is_available() else "cpu",
        amp=False,
        freeze=8,
        optimizer="AdamW",
        lr0=0.0007,
        warmup_bias_lr=0.001,
        mosaic=0.35,
        close_mosaic=4,
        plots=False,
        project=str(root / "runs"),
        name="fdm4",
        exist_ok=False,
        seed=42,
    )
