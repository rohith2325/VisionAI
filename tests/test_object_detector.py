import unittest
from unittest.mock import patch, MagicMock

from vision.object_detector import ObjectDetector


class TestObjectDetector(unittest.TestCase):

    @patch("vision.object_detector.YOLO")
    def test_detector_loads_model(self, mock_yolo):
        detector = ObjectDetector()

        mock_yolo.assert_called_once_with("yolo11n.pt")
        self.assertIsNotNone(detector.model)

    @patch("vision.object_detector.YOLO")
    def test_empty_frame_returns_empty_list(self, mock_yolo):
        detector = ObjectDetector()

        result = detector.detect(None)

        self.assertEqual(result, [])

    @patch("vision.object_detector.YOLO")
    def test_detection_returns_expected_data(self, mock_yolo):
        detector = ObjectDetector()

        box = MagicMock()
        box.cls = [MagicMock()]
        box.cls[0].item.return_value = 0
        box.conf = [MagicMock()]
        box.conf[0].item.return_value = 0.95
        box.xyxy = [MagicMock()]
        box.xyxy[0].tolist.return_value = [10, 20, 100, 120]

        result_item = MagicMock()
        result_item.boxes = [box]

        detector.model.names = {0: "person"}
        detector.model.predict.return_value = [result_item]

        result = detector.detect(MagicMock(size=100))

        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["label"], "person")
        self.assertEqual(result[0]["confidence"], 0.95)


if __name__ == "__main__":
    unittest.main()