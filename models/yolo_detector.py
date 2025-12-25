from ultralytics import YOLO

class YOLODetector:
    def __init__(self, model_path):
        self.model = YOLO(model_path)

    def detect(self, frame):
        return self.model.track(
            frame,
            persist=True,
            tracker="bytetrack.yaml"
        )[0]
