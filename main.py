"""VisionAI - Real-Time Computer Vision Assistant."""

import time
import cv2

from camera.webcam import WebcamStream
from utils.config import load_config
from utils.fps import FPSCounter
from vision.inference import FrameAnalyzer
from vision.model import VisionLanguageModel
from vision.object_detector import ObjectDetector


def draw_detections(frame, detections):
    """Draw YOLO bounding boxes and confidence scores."""

    for item in detections:
        x1, y1, x2, y2 = item["box"]
        label = item["label"]
        confidence = item["confidence"]

        color = (0, 220, 100)

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        text = f"{label} {confidence:.0%}"

        cv2.putText(
            frame,
            text,
            (x1, max(20, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2,
            cv2.LINE_AA,
        )

    return frame


def draw_panel(frame, caption, objects, actions, fps_value, error=None):
    """Display VisionAI analysis information."""

    height, width = frame.shape[:2]
    panel_width = min(440, width - 20)
    panel_height = min(230, height - 20)

    overlay = frame.copy()

    cv2.rectangle(
        overlay,
        (10, 10),
        (10 + panel_width, 10 + panel_height),
        (20, 20, 28),
        -1,
    )

    cv2.addWeighted(overlay, 0.82, frame, 0.18, 0, frame)

    x, y = 25, 38
    line_height = 25

    def write(text, color=(255, 255, 255), scale=0.55):
        nonlocal y

        cv2.putText(
            frame,
            text[:55],
            (x, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            color,
            1,
            cv2.LINE_AA,
        )
        y += line_height

    write("VISIONAI | OBJECT DETECTION", (0, 220, 255), 0.65)
    write(f"FPS: {fps_value:.1f}", (100, 255, 100))

    object_text = ", ".join(objects) if objects else "None detected"
    write(f"Objects: {object_text}")

    action_text = ", ".join(actions) if actions else "None detected"
    write(f"Actions: {action_text}")

    write("Description:")

    caption = caption or "Waiting for analysis..."
    words = caption.split()
    current_line = ""

    for word in words:
        test_line = f"{current_line} {word}".strip()

        if len(test_line) > 48:
            write(current_line)
            current_line = word
        else:
            current_line = test_line

    if current_line:
        write(current_line)

    if error:
        write("Analysis error: " + error, (0, 100, 255))

    return frame


def main():
    config = load_config()

    print("=" * 45)
    print("       VISIONAI - COMPUTER VISION")
    print("=" * 45)

    analyzer = None
    webcam = None

    try:
        print("\nLoading BLIP image captioning model...")

        vision_model = VisionLanguageModel(
            model_name=config.model_name,
            device_preference=config.device,
        )

        print("\nLoading YOLO object detection model...")

        detector = ObjectDetector(
            model_name="yolo11n.pt",
            confidence=config.confidence_threshold,
            device="cpu",
        )

        analyzer = FrameAnalyzer(
            config,
            vision_model,
            detector,
        )

        print("\nStarting webcam...")

        # WebcamStream uses 'index', not 'camera_index'.
        webcam = WebcamStream(
            index=config.camera_index,
            width=config.frame_width,
            height=config.frame_height,
        )

        webcam.start()

        fps_counter = FPSCounter()

        print("\nVisionAI is running!")
        print("Press Q or ESC to exit.")

        while True:
            frame = webcam.read()

            if frame is None:
                time.sleep(0.01)
                continue

            analyzer.analyze(frame)
            description = analyzer.latest()

            display_frame = draw_detections(
                frame.copy(),
                description.detections,
            )

            display_frame = draw_panel(
                display_frame,
                description.caption,
                description.objects,
                description.actions,
                fps_counter.tick(),
                description.error,
            )

            cv2.imshow(config.window_name, display_frame)

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q") or key == 27:
                break

    except KeyboardInterrupt:
        print("\nVisionAI stopped by user.")

    except Exception as exc:
        print(f"\nVisionAI error: {type(exc).__name__}: {exc}")

    finally:
        if analyzer is not None:
            analyzer.close()

        if webcam is not None:
            webcam.stop()

        cv2.destroyAllWindows()
        print("\nVisionAI closed.")


if __name__ == "__main__":
    main()