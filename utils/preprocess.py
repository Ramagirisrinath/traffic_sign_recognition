"""Image preprocessing helpers for training and inference."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps


def _to_pil_rgb(image_path_or_pil: str | Path | Image.Image | np.ndarray) -> Image.Image:
    """Convert supported image inputs to an RGB PIL image."""
    if isinstance(image_path_or_pil, (str, Path)):
        return Image.open(image_path_or_pil).convert("RGB")

    if isinstance(image_path_or_pil, Image.Image):
        return image_path_or_pil.convert("RGB")

    if isinstance(image_path_or_pil, np.ndarray):
        array = image_path_or_pil
        if array.dtype != np.uint8:
            array = np.clip(array * 255 if array.max() <= 1.0 else array, 0, 255).astype(
                np.uint8
            )
        if array.ndim == 2:
            return Image.fromarray(array).convert("RGB")
        if array.ndim == 3 and array.shape[-1] in (3, 4):
            return Image.fromarray(array).convert("RGB")

    raise TypeError("Input must be a path, PIL Image, or numpy array.")


def preprocess_image(
    image_path_or_pil: str | Path | Image.Image | np.ndarray,
    target_size: tuple[int, int] = (64, 64),
) -> np.ndarray:
    """Resize, normalize, and batch an image for model prediction."""
    pil_image = _to_pil_rgb(image_path_or_pil)
    resized = pil_image.resize(target_size, Image.Resampling.LANCZOS)
    image_array = np.asarray(resized, dtype=np.float32) / 255.0
    return np.expand_dims(image_array, axis=0)


def pil_to_display(pil_image: Image.Image, size: tuple[int, int] = (300, 300)) -> Image.Image:
    """Resize an image with padding to fit a square display area."""
    rgb_image = pil_image.convert("RGB")
    padded = ImageOps.contain(rgb_image, size, Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", size, (15, 23, 42))
    x_offset = (size[0] - padded.width) // 2
    y_offset = (size[1] - padded.height) // 2
    canvas.paste(padded, (x_offset, y_offset))
    return canvas


def get_preprocessing_steps_display(original_pil: Image.Image) -> dict[str, Image.Image]:
    """Return preview images for original, resized, and normalized preprocessing steps."""
    original = pil_to_display(original_pil, size=(220, 220))
    resized = original_pil.convert("RGB").resize((64, 64), Image.Resampling.LANCZOS)

    normalized_array = np.asarray(resized, dtype=np.float32) / 255.0
    normalized_preview = Image.fromarray((normalized_array * 255).astype(np.uint8))
    normalized_preview = pil_to_display(normalized_preview, size=(220, 220))

    return {
        "original": original,
        "resized": resized.resize((220, 220), Image.Resampling.NEAREST),
        "normalized_preview": normalized_preview,
    }


def image_metadata(pil_image: Image.Image, filename: str) -> dict[str, Any]:
    """Return simple image metadata for the Streamlit UI."""
    return {
        "filename": filename,
        "size": f"{pil_image.width} x {pil_image.height}",
        "format": pil_image.format or "Uploaded image",
    }
