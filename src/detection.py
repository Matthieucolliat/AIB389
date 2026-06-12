"""Détection d'objets avec YOLOS (HuggingFace)."""

from dataclasses import dataclass

import torch
from PIL import Image
from transformers import YolosForObjectDetection, YolosImageProcessor

from .config import DETECTION_MODEL, DETECTION_THRESHOLD


@dataclass
class DetectedObject:
    """Objet détecté dans une image."""

    label: str
    score: float
    box: tuple[int, int, int, int]  # x_min, y_min, x_max, y_max


class ObjectDetector:
    """Encapsule le modèle YOLOS pour la détection d'objets."""

    def __init__(self, model_name: str = DETECTION_MODEL, device: str | None = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.processor = YolosImageProcessor.from_pretrained(model_name)
        self.model = YolosForObjectDetection.from_pretrained(model_name).to(self.device)
        self.model.eval()
        self.id2label = self.model.config.id2label

    def detect(
        self,
        image: Image.Image,
        threshold: float = DETECTION_THRESHOLD,
    ) -> list[DetectedObject]:
        """Détecte les objets présents dans l'image."""
        inputs = self.processor(images=image, return_tensors="pt")
        inputs = {key: value.to(self.device) for key, value in inputs.items()}

        with torch.no_grad():
            outputs = self.model(**inputs)

        target_sizes = torch.tensor([image.size[::-1]])
        results = self.processor.post_process_object_detection(
            outputs, threshold=threshold, target_sizes=target_sizes
        )[0]

        detections: list[DetectedObject] = []
        for score, label_id, box in zip(
            results["scores"], results["labels"], results["boxes"]
        ):
            x_min, y_min, x_max, y_max = box.tolist()
            detections.append(
                DetectedObject(
                    label=self.id2label[label_id.item()],
                    score=round(score.item(), 4),
                    box=(
                        int(x_min),
                        int(y_min),
                        int(x_max),
                        int(y_max),
                    ),
                )
            )

        return detections
