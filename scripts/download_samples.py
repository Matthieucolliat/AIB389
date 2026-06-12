# télécharge quelques images COCO pour tester

import sys
from pathlib import Path

import requests

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT_ROOT / "data" / "sample_images"

# plusieurs urls au cas où l'une ne marche plus (ça arrive avec COCO)
SAMPLE_URLS = {
    "street_scene.jpg": [
        "http://images.cocodataset.org/val2017/000000039769.jpg",
    ],
    "living_room.jpg": [
        "http://images.cocodataset.org/val2017/000000252219.jpg",
    ],
    "bus_scene.jpg": [
        "http://images.cocodataset.org/val2017/000000061805.jpg",
        "https://ultralytics.com/images/bus.jpg",
    ],
}


def download_file(url, dest):
    r = requests.get(url, timeout=30)
    r.raise_for_status()
    dest.write_bytes(r.content)


def download_samples():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Téléchargement vers {OUTPUT_DIR}...\n")

    errors = 0

    for filename, urls in SAMPLE_URLS.items():
        dest = OUTPUT_DIR / filename
        if dest.exists():
            print(f"  Déjà là : {filename}")
            continue

        print(f"  {filename}...")
        ok = False

        for url in urls:
            try:
                download_file(url, dest)
                print(f"    OK ({dest.stat().st_size // 1024} Ko)")
                ok = True
                break
            except requests.RequestException as e:
                print(f"    raté ({url}) : {e}")

        if not ok:
            print(f"  Impossible de récupérer {filename}", file=sys.stderr)
            errors += 1

    if errors:
        return 1

    print("\nC'est bon. Lance : python main.py --sample")
    return 0


if __name__ == "__main__":
    raise SystemExit(download_samples())
