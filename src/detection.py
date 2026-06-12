# détection d'objets avec YOLOS (via HuggingFace)

from dataclasses import dataclass

import torch
from PIL import Image
from transformers import YolosForObjectDetection, YolosImageProcessor

from .config import DETECTION_MODEL, DETECTION_THRESHOLD


@dataclass
class DetectedObject:
    label: str
    score: float
    box: tuple[int, int, int, int]  # x_min, y_min, x_max, y_max


class ObjectDetector:
    def __init__(self, model_name=DETECTION_MODEL, device=None):
        # cuda si dispo, sinon cpu (un peu lent mais ça marche)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.processor = YolosImageProcessor.from_pretrained(model_name)
        self.model = YolosForObjectDetection.from_pretrained(model_name).to(self.device)
        self.model.eval()
        self.id2label = self.model.config.id2label

    def detect(self, image: Image.Image, threshold=DETECTION_THRESHOLD):
        inputs = self.processor(images=image, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self.model(**inputs)

        # post_process renvoie scores, labels et boxes
        target_sizes = torch.tensor([image.size[::-1]])  # (h, w)
        results = self.processor.post_process_object_detection(
            outputs, threshold=threshold, target_sizes=target_sizes
        )[0]

        detections = []
        for score, label_id, box in zip(
            results["scores"], results["labels"], results["boxes"]
        ):
            x_min, y_min, x_max, y_max = box.tolist()
            detections.append(
                DetectedObject(
                    label=self.id2label[label_id.item()],
                    score=round(score.item(), 4),
                    box=(int(x_min), int(y_min), int(x_max), int(y_max)),
                )
            )

        return detections
