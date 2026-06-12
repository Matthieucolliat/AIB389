"""Télécharge quelques images de test depuis des sources publiques."""

import sys
from pathlib import Path

import requests

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT_ROOT / "data" / "sample_images"

# Chaque entrée peut avoir plusieurs URLs de secours
SAMPLE_URLS: dict[str, list[str]] = {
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


def download_file(url: str, dest: Path) -> None:
    response = requests.get(url, timeout=30)
    response.raise_for_status()
    dest.write_bytes(response.content)


def download_samples() -> int:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Téléchargement vers {OUTPUT_DIR}...\n")

    errors = 0

    for filename, urls in SAMPLE_URLS.items():
        dest = OUTPUT_DIR / filename
        if dest.exists():
            print(f"  Déjà présent : {filename}")
            continue

        print(f"  Téléchargement : {filename}")
        success = False

        for url in urls:
            try:
                download_file(url, dest)
                size_kb = dest.stat().st_size // 1024
                print(f"  OK ({size_kb} Ko) — {url}")
                success = True
                break
            except requests.RequestException as exc:
                print(f"  Échec ({url}) : {exc}")

        if not success:
            print(f"  Erreur : impossible de télécharger {filename}", file=sys.stderr)
            errors += 1

    if errors:
        print(f"\n{errors} fichier(s) en échec.", file=sys.stderr)
        return 1

    print("\nTerminé. Lancez : python main.py --sample")
    return 0


if __name__ == "__main__":
    raise SystemExit(download_samples())
