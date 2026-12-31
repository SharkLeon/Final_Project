"""D8. Inference worker. All model calls stay in one thread."""

from src.d0_core.release4 import weights, release
import time
import numpy as np
import torch, cv2
from PySide6.QtCore import QObject, Signal, Slot
from src.d8_inference.detector import Detector

CLASSES = ("炒面", "层间错位", "拉丝", "翘边")
COLORS = ((67, 118, 255), (255, 197, 57), (175, 232, 33), (226, 124, 210))
torch.set_num_threads(3)
cv2.setNumThreads(1)


class Worker(QObject):
    done = Signal(int, object)

    @Slot(int, object, float)
    def infer(self, token, image, conf):
        try:
            if not hasattr(self, "model"):
                self.model = Detector(weights())
                if len(self.model.model.names) != 4:
                    raise ValueError("权重与四类配置不匹配")
            start = time.perf_counter()
            gpu = torch.cuda.is_available()
            result = self.model(
                image,
                imgsz=release()["size"],
                conf=conf,
                verbose=False,
                device=0 if gpu else "cpu",
                half=gpu,
            )[0]
            boxes = result.boxes.data.cpu().numpy().tolist()
            self.done.emit(token, (boxes, (time.perf_counter() - start) * 1000))
        except Exception as exc:
            self.done.emit(token, str(exc))


def overlay(image, boxes, ref=False):
    img = image.copy()
    for x, y, r, b, score, c in boxes:
        c = int(c)
        color = COLORS[c]
        cv2.rectangle(img, (int(x), int(y)), (int(r), int(b)), color, 2)
        label = f"{c + 1} " + ("REF" if ref else f"{score:.0%}")
        cv2.putText(
            img,
            label,
            (int(x), max(16, int(y) - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 0, 0),
            3,
            cv2.LINE_AA,
        )
        cv2.putText(
            img,
            label,
            (int(x), max(16, int(y) - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            1,
            cv2.LINE_AA,
        )
    return img


class Rule:
    """Each class needs its own consecutive detections."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.streak = [0] * 4

    def apply(self, boxes, threshold):
        best = {}
        for *_, score, c in boxes:
            c = int(c)
            best[c] = max(best.get(c, 0), score)
        self.streak = [n + 1 if i in best else 0 for i, n in enumerate(self.streak)]
        return best, [i for i in best if self.streak[i] >= threshold]
