from pathlib import Path

# Chemins du projet
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "sample_images"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

# Modèles HuggingFace (entraînés sur COCO — classes cohérentes)
DETECTION_MODEL = "hustvl/yolos-small"
SEGMENTATION_MODEL = "facebook/mask2former-swin-small-coco-instance"

# Seuils
DETECTION_THRESHOLD = 0.7
SEGMENTATION_THRESHOLD = 0.5

# Marge autour des crops (fraction de la bbox)
CROP_PADDING = 0.05

# Visualisation
MASK_ALPHA = 0.45
