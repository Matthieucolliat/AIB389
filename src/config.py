from pathlib import Path

# chemins utiles dans le projet
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "sample_images"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

# les deux modèles sont entraînés sur COCO donc les classes matchent
DETECTION_MODEL = "hustvl/yolos-small"
SEGMENTATION_MODEL = "facebook/mask2former-swin-small-coco-instance"

DETECTION_THRESHOLD = 0.7
SEGMENTATION_THRESHOLD = 0.5

CROP_PADDING = 0.05  # un peu de marge autour de la bbox
