"""High-level frame analysis pipeline for VisionAI."""

from __future__ import annotations

import re
import time
import threading
from collections import Counter, deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Tuple

import cv2
from PIL import Image

from utils.config import AppConfig
from vision.model import VisionLanguageModel
from vision.object_detector import ObjectDetector


class DescriptionSmoother:
    """Stabilizes captions using a sliding history window."""

    def __init__(self, window: int) -> None:
        self.window = max(1, window)
        self.history: Deque[str] = deque(maxlen=self.window)

    def push(self, caption: str) -> str:
        self.history.append(caption)

        if len(self.history) == 1:
            return caption

        counts = Counter(self.history)
        common = counts.most_common(1)[0][0]

        return common if counts[common] > 1 else self.history[-1]


class ObjectActionExtractor:
    """Extract basic actions from BLIP descriptions."""

    ACTION_PATTERNS = {
        "holding": [r"\bholding\b", r"\bholds\b", r"\bheld\b"],
        "showing": [r"\bshowing\b", r"\bshows\b"],
        "pointing": [r"\bpointing\b", r"\bpoints\b"],
        "drinking": [r"\bdrinking\b", r"\bdrinks\b"],
        "typing": [r"\btyping\b", r"\btypes\b"],
        "reading": [r"\breading\b", r"\breads\b"],
        "smiling": [r"\bsmiling\b", r"\bsmiles\b"],
        "talking": [r"\btalking\b", r"\bspeaking\b"],
        "sitting": [r"\bsitting\b", r"\bsits\b"],
        "standing": [r"\bstanding\b", r"\bstands\b"],
        "looking": [r"\blooking\b", r"\blooks\b"],
        "presenting": [r"\bpresenting\b", r"\bpresents\b"],
        "taking a picture": [
            r"\btaking\s+(?:a\s+)?picture\b",
            r"\btaking\s+(?:a\s+)?photo\b",
            r"\bphotographing\b",
        ],
    }

    def extract(self, caption: str) -> List[str]:
        text = caption.lower()

        return sorted([
            action
            for action, patterns in self.ACTION_PATTERNS.items()
            if any(re.search(pattern, text) for pattern in patterns)
        ])


@dataclass
class FrameDescription:
    caption: str
    objects: List[str]
    actions: List[str]
    timestamp: float
    detections: List[Dict] = field(default_factory=list)
    error: Optional[str] = None


class FrameAnalyzer:
    """Coordinates YOLO detection and BLIP image captioning."""

    def __init__(
        self,
        config: AppConfig,
        model: VisionLanguageModel,
        detector: ObjectDetector,
    ) -> None:
        self.config = config
        self.model = model
        self.detector = detector

        self.smoother = DescriptionSmoother(
            config.smoothing_window
        )
        self.extractor = ObjectActionExtractor()

        self._last_sample = 0.0
        self._frame_lock = threading.Lock()
        self._state_lock = threading.Lock()

        self._latest_frame = None
        self._running = True

        self._state = FrameDescription(
            caption="Initializing vision models...",
            objects=[],
            actions=[],
            timestamp=time.perf_counter(),
        )

        self._worker = threading.Thread(
            target=self._worker_loop,
            name="VisionAI-Analyzer",
            daemon=True,
        )
        self._worker.start()

    def _idle(self) -> None:
        time.sleep(
            max(1, self.config.worker_idle_sleep_ms) / 1000.0
        )

    def _should_sample(self, now: float) -> bool:
        interval = max(
            0.05,
            self.config.sample_interval_ms / 1000.0,
        )
        return now - self._last_sample >= interval

    def _downscale(self, frame):
        target = max(64, self.config.inference_short_side)
        height, width = frame.shape[:2]
        short_side = min(height, width)

        if short_side <= target:
            return frame

        scale = target / short_side
        new_size = (
            max(1, int(width * scale)),
            max(1, int(height * scale)),
        )

        return cv2.resize(
            frame,
            new_size,
            interpolation=cv2.INTER_AREA,
        )

    def _to_pil(self, frame) -> Image.Image:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        return Image.fromarray(rgb)

    def _set_state(self, state: FrameDescription) -> None:
        with self._state_lock:
            self._state = state

    def _process(self, frame, now: float) -> None:
        # YOLO detects objects directly from the camera frame.
        detections = self.detector.detect(frame)

        objects = sorted({
            item["label"] for item in detections
        })

        # BLIP generates a natural-language scene description.
        image = self._to_pil(self._downscale(frame))

        caption = self.model.describe(
            image,
            max_tokens=self.config.max_caption_tokens,
        )

        if not caption:
            raise RuntimeError(
                "The AI model returned an empty description."
            )

        smoothed = self.smoother.push(caption)
        actions = self.extractor.extract(smoothed)

        self._set_state(
            FrameDescription(
                caption=smoothed,
                objects=objects,
                actions=actions,
                timestamp=now,
                detections=detections,
            )
        )

    def _worker_loop(self) -> None:
        while self._running:
            now = time.perf_counter()

            if not self._should_sample(now):
                self._idle()
                continue

            with self._frame_lock:
                frame = (
                    self._latest_frame.copy()
                    if self._latest_frame is not None
                    else None
                )
                self._latest_frame = None

            if frame is None:
                self._idle()
                continue

            self._last_sample = now

            try:
                self._process(frame, now)

            except Exception as exc:
                previous = self.latest()

                self._set_state(
                    FrameDescription(
                        caption=previous.caption,
                        objects=previous.objects,
                        actions=previous.actions,
                        timestamp=time.perf_counter(),
                        detections=previous.detections,
                        error=f"{type(exc).__name__}: {exc}",
                    )
                )

                self._idle()

    def analyze(self, frame) -> FrameDescription:
        """Submit a webcam frame and return current analysis."""

        if frame is not None:
            with self._frame_lock:
                self._latest_frame = frame.copy()

        return self.latest()

    def latest(self) -> FrameDescription:
        """Return a thread-safe analysis snapshot."""

        with self._state_lock:
            return FrameDescription(
                caption=self._state.caption,
                objects=list(self._state.objects),
                actions=list(self._state.actions),
                timestamp=self._state.timestamp,
                detections=[
                    dict(item) for item in self._state.detections
                ],
                error=self._state.error,
            )

    def close(self) -> None:
        """Stop the background analysis worker."""

        self._running = False

        if self._worker.is_alive():
            self._worker.join(timeout=5.0)