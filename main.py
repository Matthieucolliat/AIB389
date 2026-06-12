# lancement en ligne de commande

import argparse
import logging
import sys
from pathlib import Path

from src.config import DATA_DIR, OUTPUT_DIR
from src.pipeline import ImageAnalysisPipeline


def parse_args():
    parser = argparse.ArgumentParser(
        description="Détection YOLOS + segmentation Mask2Former sur une image"
    )
    parser.add_argument("-i", "--image", type=Path, help="Image à analyser")
    parser.add_argument("-o", "--output", type=Path, default=OUTPUT_DIR, help="Dossier de sortie")
    parser.add_argument("-t", "--threshold", type=float, default=0.7, help="Seuil de détection")
    parser.add_argument("--save-crops", action="store_true", help="Sauvegarder les crops")
    parser.add_argument("--sample", action="store_true", help="Prendre une image de data/sample_images/")
    return parser.parse_args()


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    args = parse_args()

    if args.sample:
        images = sorted(DATA_DIR.glob("*"))
        images = [p for p in images if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}]
        if not images:
            print("Pas d'image dans data/sample_images/ -> python scripts/download_samples.py", file=sys.stderr)
            return 1
        image_path = images[0]
    elif args.image:
        image_path = args.image
    else:
        print("Utilise --image ou --sample", file=sys.stderr)
        return 1

    if not image_path.exists():
        print(f"Fichier introuvable : {image_path}", file=sys.stderr)
        return 1

    pipeline = ImageAnalysisPipeline()
    report = pipeline.run(
        image_path,
        output_dir=args.output,
        detection_threshold=args.threshold,
        save_crops=args.save_crops,
    )

    print("\n--- Résultat ---")
    print(f"Source   : {report['source_image']}")
    print(f"Résultat : {report['output_image']}")
    print(f"Rapport  : {report['report_path']}")
    print(f"Détections : {len(report['detections'])} | Masques : {report['masks_found']}")

    for d in report["detections"]:
        print(f"  - {d['label']} ({d['score']}) {d['box']}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
