from src.d7_export.accelerator import accelerate
from ultralytics import YOLO


class Detector:
    def __init__(self, path):
        self.model = YOLO(str(path))
        self.ready = False

    def __call__(self, frame, **args):
        fast = args["half"]
        result = self.model(frame, rect=False, **args)
        if fast and not self.ready:
            accelerate(self.model)
            self.ready = True
        return result
