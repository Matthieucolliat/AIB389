# crop des objets détectés + segmentation avec Mask2Former

import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation

from .config import CROP_PADDING, SEGMENTATION_MODEL, SEGMENTATION_THRESHOLD
from .detection import DetectedObject


def crop_object(image, box, padding=CROP_PADDING):
    """Découpe la zone de la bbox avec un peu de marge."""
    width, height = image.size
    x_min, y_min, x_max, y_max = box

    box_w = x_max - x_min
    box_h = y_max - y_min
    pad_x = int(box_w * padding)
    pad_y = int(box_h * padding)

    # on reste dans les limites de l'image
    x_min = max(0, x_min - pad_x)
    y_min = max(0, y_min - pad_y)
    x_max = min(width, x_max + pad_x)
    y_max = min(height, y_max + pad_y)

    crop = image.crop((x_min, y_min, x_max, y_max))
    return crop, (x_min, y_min, x_max, y_max)


class InstanceSegmenter:
    def __init__(self, model_name=SEGMENTATION_MODEL, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.processor = AutoImageProcessor.from_pretrained(model_name)
        self.model = Mask2FormerForUniversalSegmentation.from_pretrained(model_name).to(self.device)
        self.model.eval()

    def segment_crop(self, crop, threshold=SEGMENTATION_THRESHOLD):
        inputs = self.processor(images=crop, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self.model(**inputs)

        results = self.processor.post_process_instance_segmentation(
            outputs,
            target_sizes=[crop.size[::-1]],
            threshold=threshold,
        )[0]

        if not results["segments_info"]:
            return None

        # dans un crop y'a souvent qu'un objet, on prend celui avec le meilleur score
        best = max(results["segments_info"], key=lambda info: info["score"])
        mask = results["segmentation"].numpy() == best["id"]
        return mask.astype(bool)

    def segment_detected_object(self, image, detection, threshold=SEGMENTATION_THRESHOLD):
        crop, crop_box = crop_object(image, detection.box)
        mask = self.segment_crop(crop, threshold=threshold)
        return mask, crop_box
