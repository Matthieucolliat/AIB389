"""Point d'entrée CLI du projet AIB389."""

import argparse
import logging
import sys
from pathlib import Path

from src.config import DATA_DIR, OUTPUT_DIR
from src.pipeline import ImageAnalysisPipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Pipeline de détection (YOLOS) et segmentation (Mask2Former) sur une image."
    )
    parser.add_argument(
        "--image",
        "-i",
        type=Path,
        help="Chemin vers l'image à analyser.",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=Path,
        default=OUTPUT_DIR,
        help=f"Dossier de sortie (défaut : {OUTPUT_DIR}).",
    )
    parser.add_argument(
        "--threshold",
        "-t",
        type=float,
        default=0.7,
        help="Seuil de confiance pour la détection (défaut : 0.7).",
    )
    parser.add_argument(
        "--save-crops",
        action="store_true",
        help="Sauvegarder les crops de chaque objet détecté.",
    )
    parser.add_argument(
        "--sample",
        action="store_true",
        help="Utiliser la première image du dossier data/sample_images/.",
    )
    return parser.parse_args()


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )

    args = parse_args()

    if args.sample:
        images = sorted(DATA_DIR.glob("*"))
        images = [path for path in images if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}]
        if not images:
            print(
                "Aucune image dans data/sample_images/. "
                "Lancez : python scripts/download_samples.py",
                file=sys.stderr,
            )
            return 1
        image_path = images[0]
    elif args.image:
        image_path = args.image
    else:
        print("Indiquez --image <chemin> ou --sample.", file=sys.stderr)
        return 1

    if not image_path.exists():
        print(f"Image introuvable : {image_path}", file=sys.stderr)
        return 1

    pipeline = ImageAnalysisPipeline()
    report = pipeline.run(
        image_path,
        output_dir=args.output,
        detection_threshold=args.threshold,
        save_crops=args.save_crops,
    )

    print("\n--- Résultat ---")
    print(f"Image source  : {report['source_image']}")
    print(f"Image résultat: {report['output_image']}")
    print(f"Rapport JSON  : {report['report_path']}")
    print(f"Objets détectés: {len(report['detections'])}")
    print(f"Masques trouvés: {report['masks_found']}")

    for detection in report["detections"]:
        box = detection["box"]
        print(f"  - {detection['label']} ({detection['score']}) bbox={box}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
