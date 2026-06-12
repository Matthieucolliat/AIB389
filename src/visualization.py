"""Visualisation des masques de segmentation sur l'image originale."""

import numpy as np
from PIL import Image, ImageDraw

from .config import MASK_ALPHA
from .detection import DetectedObject


# Palette de couleurs distinctes pour chaque objet
COLORS = [
    (255, 99, 71),
    (60, 179, 113),
    (65, 105, 225),
    (255, 165, 0),
    (186, 85, 211),
    (0, 206, 209),
    (220, 20, 60),
    (154, 205, 50),
]


def _blend_mask(base: np.ndarray, mask: np.ndarray, color: tuple[int, int, int], alpha: float) -> np.ndarray:
    """Superpose un masque coloré semi-transparent sur l'image."""
    overlay = base.copy()
    for channel in range(3):
        overlay[:, :, channel] = np.where(
            mask,
            (1 - alpha) * overlay[:, :, channel] + alpha * color[channel],
            overlay[:, :, channel],
        )
    return overlay


def project_mask_to_image(
    image_size: tuple[int, int],
    crop_box: tuple[int, int, int, int],
    crop_mask: np.ndarray,
) -> np.ndarray:
    """Projette un masque de crop vers les coordonnées de l'image complète."""
    width, height = image_size
    full_mask = np.zeros((height, width), dtype=bool)

    x_min, y_min, x_max, y_max = crop_box
    crop_h, crop_w = crop_mask.shape
    expected_h = y_max - y_min
    expected_w = x_max - x_min

    if crop_h != expected_h or crop_w != expected_w:
        mask_img = Image.fromarray(crop_mask.astype(np.uint8) * 255)
        mask_img = mask_img.resize((expected_w, expected_h), Image.Resampling.NEAREST)
        crop_mask = np.array(mask_img) > 127

    full_mask[y_min:y_max, x_min:x_max] = crop_mask
    return full_mask


def draw_results(
    image: Image.Image,
    detections: list[DetectedObject],
    masks: list[np.ndarray | None],
    alpha: float = MASK_ALPHA,
) -> Image.Image:
    """
    Crée l'image finale avec masques de segmentation et labels.
    `masks` doit être aligné avec `detections`.
    """
    base = np.array(image.convert("RGB"), dtype=np.float32)
    result = base.copy()

    for index, (detection, mask) in enumerate(zip(detections, masks)):
        if mask is None:
            continue

        color = COLORS[index % len(COLORS)]
        result = _blend_mask(result, mask, color, alpha)

    result_image = Image.fromarray(result.astype(np.uint8))
    draw = ImageDraw.Draw(result_image)

    for index, detection in enumerate(detections):
        x_min, y_min, x_max, y_max = detection.box
        color = COLORS[index % len(COLORS)]
        draw.rectangle([x_min, y_min, x_max, y_max], outline=color, width=2)
        label = f"{detection.label} ({detection.score:.2f})"
        draw.text((x_min + 4, max(0, y_min - 14)), label, fill=color)

    return result_image
