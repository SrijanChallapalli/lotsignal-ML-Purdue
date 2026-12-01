"""Classify images from the command line.

    python predict.py path/to/image.tif [more images...] [--model "ResNet50 from scratch"]
"""

import argparse
from pathlib import Path

from PIL import Image

from landuse.model import Classifier, load_specs

ROOT = Path(__file__).parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("images", nargs="+", type=Path)
    parser.add_argument("--config", default=ROOT / "models.json", type=Path)
    parser.add_argument("--model", help="model name from models.json (default: first one)")
    parser.add_argument("--top-k", type=int, default=3)
    args = parser.parse_args()

    specs = load_specs(args.config)
    spec = next((s for s in specs if s.name == args.model), None) if args.model else specs[0]
    if spec is None:
        raise SystemExit(f"Unknown model {args.model!r}. Options: {[s.name for s in specs]}")

    clf = Classifier(spec)
    for path in args.images:
        preds = clf.predict(Image.open(path), top_k=args.top_k)
        ranked = ", ".join(f"{c} {p:.1%}" for c, p in preds.items())
        print(f"{path}: {ranked}")


if __name__ == "__main__":
    main()
