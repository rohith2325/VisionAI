"""Vision-language model wrapper for VisionAI."""

from __future__ import annotations

import threading

import torch
from PIL import Image
from transformers import BlipForConditionalGeneration, BlipProcessor


class VisionLanguageModel:
    """Loads BLIP and generates descriptions for images."""

    def __init__(
        self,
        model_name: str,
        device_preference: str = "auto",
    ) -> None:
        self.model_name = model_name
        self.device = self._select_device(device_preference)

        print(f"Loading model: {model_name}")
        print(f"Using device: {self.device}")

        try:
            self.processor = BlipProcessor.from_pretrained(
                model_name
            )

            self.model = BlipForConditionalGeneration.from_pretrained(
                model_name
            )

            self.model.to(self.device)
            self.model.eval()

        except Exception as exc:
            raise RuntimeError(
                f"Could not load the AI model '{model_name}'. "
                "Check your internet connection, model name, "
                "and Hugging Face access."
            ) from exc

        self._lock = threading.Lock()

        print("BLIP model loaded successfully!")

    @staticmethod
    def _select_device(preference: str) -> torch.device:
        """Select CPU or CUDA based on user preference."""

        if preference == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError(
                    "CUDA was requested, but no CUDA-compatible "
                    "PyTorch GPU is available. Set APP_DEVICE=cpu "
                    "or APP_DEVICE=auto."
                )
            return torch.device("cuda")

        if preference == "cpu":
            return torch.device("cpu")

        if preference == "auto":
            if torch.cuda.is_available():
                return torch.device("cuda")
            return torch.device("cpu")

        raise ValueError(
            f"Invalid device preference: {preference}. "
            "Choose 'auto', 'cpu', or 'cuda'."
        )

    def describe(
        self,
        image: Image.Image,
        max_tokens: int = 60,
    ) -> str:
        """Generate a natural-language image description."""

        if not isinstance(image, Image.Image):
            raise TypeError(
                "Expected a PIL Image object."
            )

        if image.width <= 0 or image.height <= 0:
            raise ValueError("The input image is empty.")

        image = image.convert("RGB")
        max_tokens = max(1, min(int(max_tokens), 256))

        try:
            with self._lock:
                with torch.inference_mode():
                    inputs = self.processor(
                        images=image,
                        return_tensors="pt",
                    )

                    inputs = {
                        key: value.to(self.device)
                        for key, value in inputs.items()
                    }

                    output_ids = self.model.generate(
                        **inputs,
                        max_new_tokens=max_tokens,
                        num_beams=3,
                        repetition_penalty=1.1,
                    )

                caption = self.processor.decode(
                    output_ids[0],
                    skip_special_tokens=True,
                )

            return caption.strip()

        except Exception as exc:
            raise RuntimeError(
                f"Image analysis failed: {exc}"
            ) from exc