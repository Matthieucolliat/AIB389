# affichage des masques et bbox sur l'image d'origine

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import binary_erosion

from .detection import DetectedObject

# style simple, proche de ce qu'on voit avec OpenCV / YOLO
BOX_COLOR = (0, 200, 0)
MASK_COLOR = (0, 200, 0)
TEXT_COLOR = (255, 255, 255)
LABEL_BG = (0, 0, 0)


def _mask_contour(mask):
    # le contour = masque - masque rétréci
    eroded = binary_erosion(mask, iterations=2)
    return mask & ~eroded


def project_mask_to_image(image_size, crop_box, crop_mask):
    """Remet le masque du crop aux bonnes coordonnées sur l'image complète."""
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


def _draw_label(draw, text, x, y):
    # petit fond noir derrière le texte pour que ce soit lisible
    try:
        font = ImageFont.load_default(size=14)
    except TypeError:
        font = ImageFont.load_default()

    left, top, right, bottom = draw.textbbox((x, y), text, font=font)
    draw.rectangle([left - 2, top - 1, right + 2, bottom + 1], fill=LABEL_BG)
    draw.text((x, y), text, fill=TEXT_COLOR, font=font)


def draw_results(image, detections, masks):
    result = image.convert("RGB").copy()
    overlay = np.array(result)

    # contours des masques en vert
    for mask in masks:
        if mask is None:
            continue
        contour = _mask_contour(mask)
        overlay[contour] = MASK_COLOR

    result = Image.fromarray(overlay)
    draw = ImageDraw.Draw(result)

    for detection in detections:
        x_min, y_min, x_max, y_max = detection.box
        draw.rectangle([x_min, y_min, x_max, y_max], outline=BOX_COLOR, width=2)

        label = f"{detection.label} {detection.score:.0%}"
        _draw_label(draw, label, x_min + 3, max(2, y_min - 18))

    return result
