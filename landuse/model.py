"""Load Richard's .pth checkpoints and run land-use classification.

The checkpoints come from training on the UC Merced Land Use dataset (21 classes).
We don't yet know for sure how each file was saved, so the loader handles:
  * a full pickled model (torch.save(model, path))
  * a bare state_dict (torch.save(model.state_dict(), path))
  * a dict wrapping the state_dict under "state_dict" / "model_state_dict" / "model"
  * keys prefixed with "module." (saved from DataParallel)
For state_dicts, the ResNet depth and number of classes are inferred from the weights.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

# torchvision ImageFolder sorts class folders alphabetically, so this is the
# index order a model trained on the Kaggle UC Merced "Images/" folder will use.
UC_MERCED_CLASSES = [
    "agricultural", "airplane", "baseballdiamond", "beach", "buildings",
    "chaparral", "denseresidential", "forest", "freeway", "golfcourse",
    "harbor", "intersection", "mediumresidential", "mobilehomepark",
    "overpass", "parkinglot", "river", "runway", "sparseresidential",
    "storagetanks", "tenniscourt",
]

# Defaults assume standard torchvision ResNet preprocessing. Override per model
# in models.json once Richard confirms what he trained with.
DEFAULT_INPUT_SIZE = 224
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

_BLOCKS_IN_LAYER3 = {2: "resnet18", 23: "resnet101", 36: "resnet152"}
_WRAPPER_KEYS = ("state_dict", "model_state_dict", "model", "net")


@dataclass
class ModelSpec:
    name: str
    path: str
    arch: str | None = None          # e.g. "resnet50"; inferred if None
    classes: list[str] = field(default_factory=lambda: list(UC_MERCED_CLASSES))
    input_size: int = DEFAULT_INPUT_SIZE
    mean: list[float] = field(default_factory=lambda: list(IMAGENET_MEAN))
    std: list[float] = field(default_factory=lambda: list(IMAGENET_STD))


def load_specs(config_path: str | Path) -> list[ModelSpec]:
    config_path = Path(config_path)
    raw = json.loads(config_path.read_text())
    specs = []
    for entry in raw["models"]:
        path = Path(entry["path"])
        if not path.is_absolute():
            path = config_path.parent / path
        specs.append(ModelSpec(**{**entry, "path": str(path)}))
    return specs


def _unwrap_state_dict(obj: dict) -> dict:
    for key in _WRAPPER_KEYS:
        if key in obj and isinstance(obj[key], dict):
            return obj[key]
    return obj


def _strip_prefix(sd: dict, prefix: str = "module.") -> dict:
    if all(k.startswith(prefix) for k in sd):
        return {k[len(prefix):]: v for k, v in sd.items()}
    return sd


def infer_resnet_arch(sd: dict) -> str:
    """Work out which torchvision ResNet a state_dict belongs to."""
    if "conv1.weight" not in sd or "layer1.0.conv1.weight" not in sd:
        raise ValueError(
            "Checkpoint doesn't look like a torchvision ResNet "
            "(no conv1/layer1 weights). Need the model class definition to load it."
        )
    bottleneck = "layer1.0.conv3.weight" in sd
    blocks = len({k.split(".")[1] for k in sd if k.startswith("layer3.")})
    if not bottleneck:
        return "resnet18" if blocks == 2 else "resnet34"
    return _BLOCKS_IN_LAYER3.get(blocks, "resnet50")


def _build_head(sd: dict, in_features: int) -> tuple[nn.Module, int]:
    """Rebuild the classifier head from its weights (Linear, or Dropout+Linear)."""
    if "fc.weight" in sd:
        out = sd["fc.weight"].shape[0]
        return nn.Linear(in_features, out), out
    linear_idx = sorted(
        int(k.split(".")[1]) for k in sd if k.startswith("fc.") and k.endswith(".weight")
    )
    if not linear_idx:
        raise ValueError("Couldn't find the classifier (fc) weights in the checkpoint.")
    layers: list[nn.Module] = []
    prev = in_features
    for pos in range(linear_idx[-1] + 1):
        if pos in linear_idx:
            w = sd[f"fc.{pos}.weight"]
            layers.append(nn.Linear(prev, w.shape[0]))
            prev = w.shape[0]
        else:
            # Parameter-free slot: ReLU after a Linear, otherwise Dropout.
            # Dropout is a no-op at inference anyway.
            after_linear = layers and isinstance(layers[-1], nn.Linear)
            layers.append(nn.ReLU() if after_linear and pos != 0 else nn.Dropout())
    return nn.Sequential(*layers), prev


class SimpleCNN(nn.Module):
    """The from-scratch model: two conv+pool blocks then three linear layers
    (same layout as the PyTorch "training a classifier" tutorial net)."""

    def __init__(self, c1: int, c2: int, kernel: int, hidden1: int, hidden2: int,
                 flat: int, num_classes: int, in_channels: int = 3):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, c1, kernel)
        self.conv2 = nn.Conv2d(c1, c2, kernel)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(flat, hidden1)
        self.fc2 = nn.Linear(hidden1, hidden2)
        self.fc3 = nn.Linear(hidden2, num_classes)

    def forward(self, x):
        x = self.pool(torch.relu(self.conv1(x)))
        x = self.pool(torch.relu(self.conv2(x)))
        x = torch.flatten(x, 1)
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        return self.fc3(x)

    @staticmethod
    def matches(sd: dict) -> bool:
        need = {"conv1.weight", "conv2.weight", "fc1.weight", "fc2.weight", "fc3.weight"}
        return need <= sd.keys() and "bn1.weight" not in sd

    @classmethod
    def from_state_dict(cls, sd: dict) -> "SimpleCNN":
        c1, cin, k, _ = sd["conv1.weight"].shape
        c2 = sd["conv2.weight"].shape[0]
        h1, flat = sd["fc1.weight"].shape
        return cls(c1, c2, k, h1, sd["fc2.weight"].shape[0], flat,
                   sd["fc3.weight"].shape[0], cin)

    def expected_input_size(self) -> int:
        """Work back from fc1's width to the image size it was trained on."""
        side = round((self.fc1.in_features / self.conv2.out_channels) ** 0.5)
        k = self.conv1.kernel_size[0]
        return ((side * 2) + k - 1) * 2 + k - 1


def build_from_state_dict(sd: dict, arch: str | None = None) -> nn.Module:
    sd = _strip_prefix(_unwrap_state_dict(sd))
    if arch == "simple_cnn" or (arch is None and SimpleCNN.matches(sd)):
        model = SimpleCNN.from_state_dict(sd)
        model.load_state_dict(sd, strict=True)
        return model
    arch = arch or infer_resnet_arch(sd)
    model = getattr(models, arch)(weights=None)
    model.fc, _ = _build_head(sd, model.fc.in_features)
    model.load_state_dict(sd, strict=True)
    return model


def load_model(spec: ModelSpec, device: str = "cpu") -> nn.Module:
    # Richard's checkpoints are plain state_dicts, so load them safely first.
    # Only fall back to full unpickling (for a saved model object) if needed,
    # and only for checkpoints from teammates you trust.
    try:
        obj = torch.load(spec.path, map_location=device, weights_only=True)
    except Exception:
        obj = torch.load(spec.path, map_location=device, weights_only=False)
    if isinstance(obj, nn.Module):
        model = obj
    elif isinstance(obj, dict):
        model = build_from_state_dict(obj, spec.arch)
    else:
        raise TypeError(f"Unexpected checkpoint contents: {type(obj).__name__}")
    return model.to(device).eval()


def make_transform(spec: ModelSpec) -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize((spec.input_size, spec.input_size)),
        transforms.ToTensor(),
        transforms.Normalize(spec.mean, spec.std),
    ])


class Classifier:
    def __init__(self, spec: ModelSpec, device: str = "cpu"):
        self.spec = spec
        self.device = device
        self.model = load_model(spec, device)
        if isinstance(self.model, SimpleCNN):
            # This net only accepts the image size it was trained on.
            spec.input_size = self.model.expected_input_size()
        self.transform = make_transform(spec)
        n_out = self._num_outputs()
        if n_out != len(spec.classes):
            raise ValueError(
                f"{spec.name}: model has {n_out} outputs but {len(spec.classes)} "
                "class names are configured."
            )

    def _num_outputs(self) -> int:
        with torch.no_grad():
            x = torch.zeros(1, 3, self.spec.input_size, self.spec.input_size, device=self.device)
            return self.model(x).shape[1]

    @torch.no_grad()
    def predict(self, image: Image.Image, top_k: int = 3) -> dict[str, float]:
        x = self.transform(image.convert("RGB")).unsqueeze(0).to(self.device)
        probs = torch.softmax(self.model(x), dim=1)[0]
        values, idx = probs.topk(min(top_k, probs.numel()))
        return {self.spec.classes[i]: float(v) for v, i in zip(values.tolist(), idx.tolist())}
