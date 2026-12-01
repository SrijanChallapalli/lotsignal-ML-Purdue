"""Evaluate every model in models.json on UC Merced under several normalizations.

    python scripts/evaluate.py path/to/UCMerced_LandUse/Images
"""
import sys, json, time
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from landuse.model import UC_MERCED_CLASSES, Classifier, load_specs

torch.set_num_threads(max(1, torch.get_num_threads()))
root = Path(sys.argv[1])
items = [(p, UC_MERCED_CLASSES.index(p.parent.name))
         for p in sorted(root.glob("*/*.tif"))]
images = [Image.open(p).convert("RGB") for p, _ in items]
labels = torch.tensor([y for _, y in items])

NORMS = {
    "imagenet": ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    "half": ([0.5] * 3, [0.5] * 3),
    "none": ([0.0] * 3, [1.0] * 3),
}

specs = load_specs(ROOT / "models.json")
results = {}
for spec in specs:
    clf = Classifier(spec)
    for norm, (mean, std) in NORMS.items():
        tf = transforms.Compose([transforms.Resize((spec.input_size, spec.input_size)),
                                 transforms.ToTensor(), transforms.Normalize(mean, std)])
        t = time.time()
        preds = []
        with torch.no_grad():
            for i in range(0, len(images), 64):
                x = torch.stack([tf(im) for im in images[i:i + 64]])
                preds.append(clf.model(x).argmax(1))
        preds = torch.cat(preds)
        acc = (preds == labels).float().mean().item()
        conf = torch.zeros(21, 21, dtype=torch.long)
        for y, p in zip(labels.tolist(), preds.tolist()):
            conf[y, p] += 1
        results[(spec.name, norm)] = (acc, conf)
        print(f"{spec.name:36s} {norm:9s} acc={acc:.3f}  ({time.time()-t:.0f}s)", flush=True)

json.dump({f"{k[0]}|{k[1]}": {"acc": v[0], "conf": v[1].tolist()} for k, v in results.items()},
          open(ROOT / "eval_results.json", "w"))
