"""Continue from stage one, unfreezing more layers without using test images."""

from src.d3_dataset.prepare4 import config, work
from src.d0_core.runtime import root
import numpy, torch, cv2
from ultralytics import YOLO

if __name__ == "__main__":
    if (root / "runs/fdm4tune").exists():
        raise FileExistsError("Use main.py train to create a fresh experiment")
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    YOLO(str(root / "runs/fdm4/weights/best.pt")).train(
        data=str(config()),
        epochs=10,
        batch=24,
        imgsz=416,
        workers=0,
        cache="ram",
        device=0 if torch.cuda.is_available() else "cpu",
        amp=False,
        freeze=4,
        optimizer="AdamW",
        lr0=0.00012,
        warmup_bias_lr=0.00015,
        mosaic=0.2,
        close_mosaic=2,
        plots=False,
        project=str(root / "runs"),
        name="fdm4tune",
        exist_ok=False,
        seed=42,
    )
