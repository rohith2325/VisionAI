"""YOLO-based object detection for VisionAI."""

from __future__ import annotations

from typing import Dict, List

from ultralytics import YOLO


class ObjectDetector:
    """Detect objects in camera frames using YOLO."""

    def __init__(
        self,
        model_name: str = "yolo11n.pt",
        confidence: float = 0.20,
        device: str = "cpu",
        image_size: int = 960,
    ):
        self.model_name = model_name
        self.confidence = confidence
        self.device = device
        self.image_size = image_size

        print(f"Loading YOLO model: {self.model_name}")
        self.model = YOLO(self.model_name)
        print("YOLO object detector loaded successfully.")

    def detect(self, frame) -> List[Dict]:
        """Detect objects and return labels, confidence and coordinates."""

        if frame is None or frame.size == 0:
            return []

        results = self.model.predict(
            source=frame,
            conf=self.confidence,
            imgsz=self.image_size,
            device=self.device,
            iou=0.45,
            max_det=100,
            verbose=False,
        )

        detections = []

        for result in results:
            if result.boxes is None:
                continue

            for box in result.boxes:
                class_id = int(box.cls[0].item())
                confidence = float(box.conf[0].item())

                x1, y1, x2, y2 = box.xyxy[0].tolist()

                label = self.model.names[class_id]

                detections.append({
                    "label": label,
                    "confidence": confidence,
                    "box": (
                        int(x1),
                        int(y1),
                        int(x2),
                        int(y2),
                    ),
                })

        return detections