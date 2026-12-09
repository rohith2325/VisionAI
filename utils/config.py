"""Configuration settings for VisionAI."""

from dataclasses import dataclass
import os


@dataclass
class AppConfig:
    camera_index: int = 0
    frame_width: int = 1280
    frame_height: int = 720

    sample_interval_ms: int = 750
    window_name: str = "VisionAI | Live Camera"

    model_name: str = "Salesforce/blip-image-captioning-base"
    smoothing_window: int = 3
    confidence_threshold: float = 0.35
    max_caption_tokens: int = 60

    device: str = "auto"
    inference_short_side: int = 512
    worker_idle_sleep_ms: int = 15


def _get_int(name: str, default: int, minimum: int = 1) -> int:
    try:
        value = int(os.getenv(name, default))
        return max(minimum, value)
    except (TypeError, ValueError):
        return default


def _get_float(name: str, default: float) -> float:
    try:
        value = float(os.getenv(name, default))
        return min(1.0, max(0.0, value))
    except (TypeError, ValueError):
        return default


def load_config() -> AppConfig:
    """Load configuration from environment variables."""

    return AppConfig(
        camera_index=_get_int("APP_CAMERA_INDEX", 0, minimum=0),
        frame_width=_get_int("APP_FRAME_WIDTH", 1280),
        frame_height=_get_int("APP_FRAME_HEIGHT", 720),

        sample_interval_ms=_get_int("APP_SAMPLE_INTERVAL_MS", 750),
        window_name=os.getenv(
            "APP_WINDOW_NAME",
            "VisionAI | Live Camera"
        ),

        model_name=os.getenv(
            "APP_MODEL_NAME",
            "Salesforce/blip-image-captioning-base"
        ),
        smoothing_window=_get_int("APP_SMOOTHING_WINDOW", 3),
        confidence_threshold=_get_float(
            "APP_CONFIDENCE_THRESHOLD", 0.35
        ),
        max_caption_tokens=_get_int(
            "APP_MAX_CAPTION_TOKENS", 60
        ),

        device=os.getenv("APP_DEVICE", "auto").lower(),
        inference_short_side=_get_int(
            "APP_INFERENCE_SHORT_SIDE", 512
        ),
        worker_idle_sleep_ms=_get_int(
            "APP_WORKER_IDLE_SLEEP_MS", 15
        ),
    )