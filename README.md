# AIB389 — Détection & Segmentation d'images

Projet de découverte de modèles d'IA locaux multimodaux appliqué à l'analyse d'images.

## Objectif

À partir d'une image, le pipeline :

1. **Détecte** les objets avec **YOLOS** (`hustvl/yolos-small`)
2. **Extrait** chaque objet détecté (crop)
3. **Segmente** chaque crop avec **Mask2Former** (`facebook/mask2former-swin-small-coco-instance`)
4. **Produit** une image finale avec les masques superposés sur l'image d'origine

Les deux modèles sont entraînés sur le dataset **COCO** (80 classes), ce qui garantit la cohérence entre détection et segmentation.

## Architecture

```
Image
  │
  ▼
[YOLOS] ──► bounding boxes + labels
  │
  ▼ (pour chaque objet)
[Crop] ──► image extraite
  │
  ▼
[Mask2Former] ──► masque de segmentation
  │
  ▼
[Visualisation] ──► image finale annotée
```

## Structure du projet

```
AIB389/
├── main.py                 # Lancement en ligne de commande
├── requirements.txt
├── README.md
├── src/
│   ├── config.py           # Paramètres et chemins
│   ├── detection.py        # Détection YOLOS
│   ├── segmentation.py     # Crop + Mask2Former
│   ├── visualization.py    # Overlay des masques
│   ├── pipeline.py         # Orchestration complète
│   └── api.py              # API FastAPI
├── scripts/
│   └── download_samples.py # Téléchargement d'images de test (COCO)
├── data/
│   └── sample_images/      # Images de test
└── outputs/                # Résultats générés
```

## Installation

### 1. Prérequis

- Python **3.10** ou supérieur
- **8 Go de RAM** minimum recommandé
- GPU NVIDIA (CUDA) optionnel mais fortement recommandé pour la vitesse

### 2. Environnement virtuel

```bash
cd AIB389
python -m venv .venv

# Windows (PowerShell)
.venv\Scripts\Activate.ps1

# Windows (CMD)
.venv\Scripts\activate.bat

# Linux / macOS
source .venv/bin/activate
```

### 3. Dépendances

```bash
pip install -r requirements.txt
```

> **Note :** au premier lancement, HuggingFace télécharge automatiquement les poids des modèles (~500 Mo). Une connexion internet est nécessaire une seule fois.

### 4. Images de test

```bash
python scripts/download_samples.py
```

Cela télécharge 3 images du dataset COCO dans `data/sample_images/`.

## Utilisation

### Ligne de commande

Analyser une image :

```bash
python main.py --image chemin/vers/mon_image.jpg
```

Utiliser une image de test :

```bash
python main.py --sample
```

Options utiles :

```bash
python main.py --image photo.jpg --output outputs/ --threshold 0.6 --save-crops
```

| Option | Description |
|--------|-------------|
| `--image`, `-i` | Chemin de l'image à analyser |
| `--sample` | Utilise la première image de `data/sample_images/` |
| `--output`, `-o` | Dossier de sortie (défaut : `outputs/`) |
| `--threshold`, `-t` | Seuil de confiance détection (défaut : 0.7) |
| `--save-crops` | Sauvegarde les crops de chaque objet |

### Résultats générés

Pour une image `photo.jpg`, le dossier `outputs/` contient :

- `photo_result.jpg` — image avec masques et bounding boxes
- `photo_report.json` — rapport détaillé (objets, scores, coordonnées)
- `photo_crops/` — (optionnel) crops de chaque objet

### API FastAPI

Démarrer le serveur :

```bash
uvicorn src.api:app --reload --host 0.0.0.0 --port 8000
```

Documentation interactive : [http://localhost:8000/docs](http://localhost:8000/docs)

**Analyser une image** (retourne l'image annotée) :

```bash
curl -X POST "http://localhost:8000/analyze" -F "file=@data/sample_images/street_scene.jpg" --output result.jpg
```

**Obtenir le rapport JSON** :

```bash
curl -X POST "http://localhost:8000/analyze?return_json=true" -F "file=@data/sample_images/street_scene.jpg"
```

## Modèles utilisés

| Étape | Modèle | Source |
|-------|--------|--------|
| Détection | `hustvl/yolos-small` | [HuggingFace](https://huggingface.co/hustvl/yolos-small) |
| Segmentation | `facebook/mask2former-swin-small-coco-instance` | [HuggingFace](https://huggingface.co/facebook/mask2former-swin-small-coco-instance) |

Les seuils par défaut sont configurables dans `src/config.py`.

## Dépannage

| Problème | Solution |
|----------|----------|
| `CUDA out of memory` | Fermer d'autres applications GPU, ou forcer le CPU (automatique si pas de GPU) |
| Téléchargement lent | Normal au premier run ; les modèles sont mis en cache localement |
| Aucun objet détecté | Baisser le seuil : `--threshold 0.5` |
| Erreur `No module named 'src'` | Lancer depuis la racine `AIB389/` |

## Auteur

Projet réalisé dans le cadre du module AIB389 — Découverte de modèles d'IA locaux multimodaux.
