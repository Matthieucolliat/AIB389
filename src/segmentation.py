"""Segmentation d'instances avec Mask2Former (HuggingFace)."""

import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation

from .config import CROP_PADDING, SEGMENTATION_MODEL, SEGMENTATION_THRESHOLD
from .detection import DetectedObject


def crop_object(image: Image.Image, box: tuple[int, int, int, int], padding: float = CROP_PADDING) -> tuple[Image.Image, tuple[int, int, int, int]]:
    """
    Extrait la région de l'image correspondant à une bounding box.
    Retourne le crop et les coordonnées réelles utilisées (x_min, y_min, x_max, y_max).
    """
    width, height = image.size
    x_min, y_min, x_max, y_max = box

    box_w = x_max - x_min
    box_h = y_max - y_min
    pad_x = int(box_w * padding)
    pad_y = int(box_h * padding)

    x_min = max(0, x_min - pad_x)
    y_min = max(0, y_min - pad_y)
    x_max = min(width, x_max + pad_x)
    y_max = min(height, y_max + pad_y)

    crop = image.crop((x_min, y_min, x_max, y_max))
    return crop, (x_min, y_min, x_max, y_max)


class InstanceSegmenter:
    """Encapsule Mask2Former pour segmenter les objets extraits."""

    def __init__(self, model_name: str = SEGMENTATION_MODEL, device: str | None = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.processor = AutoImageProcessor.from_pretrained(model_name)
        self.model = Mask2FormerForUniversalSegmentation.from_pretrained(model_name).to(self.device)
        self.model.eval()

    def segment_crop(self, crop: Image.Image, threshold: float = SEGMENTATION_THRESHOLD) -> np.ndarray | None:
        """
        Segmente l'objet principal dans un crop.
        Retourne un masque booléen de la taille du crop, ou None si aucun masque trouvé.
        """
        inputs = self.processor(images=crop, return_tensors="pt")
        inputs = {key: value.to(self.device) for key, value in inputs.items()}

        with torch.no_grad():
            outputs = self.model(**inputs)

        results = self.processor.post_process_instance_segmentation(
            outputs,
            target_sizes=[crop.size[::-1]],
            threshold=threshold,
        )[0]

        if not results["segments_info"]:
            return None

        # On garde l'instance avec le plus grand score
        best = max(results["segments_info"], key=lambda info: info["score"])
        mask = results["segmentation"].numpy() == best["id"]
        return mask.astype(bool)

    def segment_detected_object(
        self,
        image: Image.Image,
        detection: DetectedObject,
        threshold: float = SEGMENTATION_THRESHOLD,
    ) -> tuple[np.ndarray | None, tuple[int, int, int, int]]:
        """Crop + segmentation pour un objet détecté."""
        crop, crop_box = crop_object(image, detection.box)
        mask = self.segment_crop(crop, threshold=threshold)
        return mask, crop_box
