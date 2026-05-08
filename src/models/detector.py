"""Object detection model wrapper using YOLOv11x."""

import logging

logger = logging.getLogger(__name__)


class ObjectDetector:
    """Wrapper for YOLOv11x object detection model."""

    def __init__(self, config: dict, device: str = "cuda"):
        self.config = config
        self.device = device
        self.confidence = config.get("confidence", 0.45)
        self.iou_threshold = config.get("iou_threshold", 0.5)
        self.model = None

    def load(self):
        """Load YOLO model."""
        try:
            from ultralytics import YOLO
            self.model = YOLO("yolov11x.pt")
            self.model.to(self.device)
            logger.info(f"YOLOv11x loaded on {self.device}")
        except ImportError:
            logger.warning("ultralytics not installed, using mock")

    def detect(self, frame):
        """Run detection on a single frame."""
        if self.model is None:
            return []
        results = self.model(frame, conf=self.confidence, iou=self.iou_threshold)
        return results[0].boxes.data.cpu().numpy() if results else []