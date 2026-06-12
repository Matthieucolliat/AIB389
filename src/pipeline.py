"""Pipeline complet : détection YOLOS → crop → segmentation Mask2Former → visualisation."""

import json
import logging
from dataclasses import asdict
from pathlib import Path

from PIL import Image

from .config import DETECTION_THRESHOLD, OUTPUT_DIR, SEGMENTATION_THRESHOLD
from .detection import ObjectDetector
from .segmentation import InstanceSegmenter
from .visualization import draw_results, project_mask_to_image

logger = logging.getLogger(__name__)


class ImageAnalysisPipeline:
    """Orchestre détection YOLOS, segmentation Mask2Former et rendu final."""

    def __init__(self, device: str | None = None):
        self.detector = ObjectDetector(device=device)
        self.segmenter = InstanceSegmenter(device=device)
        self.device = self.detector.device
        logger.info("Pipeline initialisé sur device=%s", self.device)

    def run(
        self,
        image_path: str | Path,
        output_dir: str | Path | None = None,
        detection_threshold: float = DETECTION_THRESHOLD,
        segmentation_threshold: float = SEGMENTATION_THRESHOLD,
        save_crops: bool = False,
    ) -> dict:
        """
        Analyse une image et sauvegarde le résultat annoté.

        Retourne un dictionnaire avec les détections, chemins de sortie et métadonnées.
        """
        image_path = Path(image_path)
        output_dir = Path(output_dir or OUTPUT_DIR)
        output_dir.mkdir(parents=True, exist_ok=True)

        image = Image.open(image_path).convert("RGB")
        logger.info("Analyse de %s (%dx%d)", image_path.name, *image.size)

        detections = self.detector.detect(image, threshold=detection_threshold)
        logger.info("%d objet(s) détecté(s)", len(detections))

        full_masks: list = []
        crop_dir = output_dir / f"{image_path.stem}_crops"
        if save_crops:
            crop_dir.mkdir(parents=True, exist_ok=True)

        for index, detection in enumerate(detections):
            crop_mask, crop_box = self.segmenter.segment_detected_object(
                image, detection, threshold=segmentation_threshold
            )

            if crop_mask is None:
                logger.warning("Aucun masque pour %s (index %d)", detection.label, index)
                full_masks.append(None)
                continue

            if save_crops:
                from .segmentation import crop_object

                crop, _ = crop_object(image, detection.box)
                crop.save(crop_dir / f"{index:02d}_{detection.label}.jpg")

            full_mask = project_mask_to_image(image.size, crop_box, crop_mask)
            full_masks.append(full_mask)

        result_image = draw_results(image, detections, full_masks)
        output_image = output_dir / f"{image_path.stem}_result.jpg"
        result_image.save(output_image, quality=95)

        report = {
            "source_image": str(image_path.resolve()),
            "output_image": str(output_image.resolve()),
            "device": self.device,
            "detections": [asdict(detection) for detection in detections],
            "masks_found": sum(mask is not None for mask in full_masks),
        }

        report_path = output_dir / f"{image_path.stem}_report.json"
        report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        report["report_path"] = str(report_path.resolve())

        logger.info("Résultat sauvegardé : %s", output_image)
        return report


def run_pipeline(
    image_path: str | Path,
    output_dir: str | Path | None = None,
    **kwargs,
) -> dict:
    """Point d'entrée simplifié pour exécuter le pipeline."""
    pipeline = ImageAnalysisPipeline()
    return pipeline.run(image_path, output_dir=output_dir, **kwargs)
