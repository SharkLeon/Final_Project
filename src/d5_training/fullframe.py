"""Stage 3: fine-tune on full frames with less scale jitter."""

from src.d0_core.runtime import root
from src.d3_dataset.prepare4 import config
import cv2, torch
from ultralytics import YOLO

if __name__ == "__main__":
    output = root / "runs" / "fullframe"
    if output.exists():
        raise FileExistsError(output)
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    model = YOLO(str(root / "runs/fdm4tune/weights/best.pt"))
    model.train(
        data=str(config()),
        epochs=4,
        imgsz=416,
        batch=24,
        workers=0,
        device=0 if torch.cuda.is_available() else "cpu",
        cache="ram",
        freeze=4,
        amp=False,
        optimizer="AdamW",
        lr0=0.00008,
        lrf=0.1,
        warmup_epochs=0.5,
        warmup_bias_lr=0.00008,
        mosaic=0.0,
        close_mosaic=0,
        scale=0.2,
        translate=0.05,
        seed=42,
        plots=False,
        project=str(output.parent),
        name=output.name,
    )
