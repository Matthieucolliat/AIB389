# enchaîne détection -> crop -> segmentation -> image finale

import json
import logging
from dataclasses import asdict
from pathlib import Path

from PIL import Image

from .config import DETECTION_THRESHOLD, OUTPUT_DIR, SEGMENTATION_THRESHOLD
from .detection import ObjectDetector
from .segmentation import InstanceSegmenter, crop_object
from .visualization import draw_results, project_mask_to_image

logger = logging.getLogger(__name__)


class ImageAnalysisPipeline:
    def __init__(self, device=None):
        self.detector = ObjectDetector(device=device)
        self.segmenter = InstanceSegmenter(device=device)
        self.device = self.detector.device
        logger.info("Pipeline prêt (%s)", self.device)

    def run(
        self,
        image_path,
        output_dir=None,
        detection_threshold=DETECTION_THRESHOLD,
        segmentation_threshold=SEGMENTATION_THRESHOLD,
        save_crops=False,
    ):
        image_path = Path(image_path)
        output_dir = Path(output_dir or OUTPUT_DIR)
        output_dir.mkdir(parents=True, exist_ok=True)

        image = Image.open(image_path).convert("RGB")
        logger.info("Analyse de %s (%dx%d)", image_path.name, *image.size)

        # étape 1 : détection
        detections = self.detector.detect(image, threshold=detection_threshold)
        logger.info("%d objet(s) trouvé(s)", len(detections))

        full_masks = []
        crop_dir = output_dir / f"{image_path.stem}_crops"
        if save_crops:
            crop_dir.mkdir(parents=True, exist_ok=True)

        # étape 2 et 3 : pour chaque objet, crop + segmentation
        for i, detection in enumerate(detections):
            crop_mask, crop_box = self.segmenter.segment_detected_object(
                image, detection, threshold=segmentation_threshold
            )

            if crop_mask is None:
                logger.warning("Pas de masque pour %s", detection.label)
                full_masks.append(None)
                continue

            if save_crops:
                crop, _ = crop_object(image, detection.box)
                crop.save(crop_dir / f"{i:02d}_{detection.label}.jpg")

            # on replace le masque sur l'image entière
            full_mask = project_mask_to_image(image.size, crop_box, crop_mask)
            full_masks.append(full_mask)

        # étape 4 : image finale
        result_image = draw_results(image, detections, full_masks)
        output_image = output_dir / f"{image_path.stem}_result.jpg"
        result_image.save(output_image, quality=95)

        report = {
            "source_image": str(image_path.resolve()),
            "output_image": str(output_image.resolve()),
            "device": self.device,
            "detections": [asdict(d) for d in detections],
            "masks_found": sum(m is not None for m in full_masks),
        }

        report_path = output_dir / f"{image_path.stem}_report.json"
        report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        report["report_path"] = str(report_path.resolve())

        logger.info("Sauvegardé : %s", output_image)
        return report


def run_pipeline(image_path, output_dir=None, **kwargs):
    pipeline = ImageAnalysisPipeline()
    return pipeline.run(image_path, output_dir=output_dir, **kwargs)
