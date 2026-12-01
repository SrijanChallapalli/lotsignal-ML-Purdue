"""Checks the loader against every way Richard might have saved the weights."""

import json

import pytest
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models

from landuse.model import (
    UC_MERCED_CLASSES, Classifier, ModelSpec, infer_resnet_arch, load_specs,
)

N = len(UC_MERCED_CLASSES)


def _resnet(arch, head="linear"):
    m = getattr(models, arch)(weights=None)
    if head == "linear":
        m.fc = nn.Linear(m.fc.in_features, N)
    elif head == "dropout":
        m.fc = nn.Sequential(nn.Dropout(0.5), nn.Linear(m.fc.in_features, N))
    elif head == "mlp":
        m.fc = nn.Sequential(nn.Linear(m.fc.in_features, 256), nn.ReLU(),
                             nn.Dropout(0.3), nn.Linear(256, N))
    return m.eval()


@pytest.mark.parametrize("arch", ["resnet18", "resnet34", "resnet50", "resnet101"])
def test_infer_arch(arch):
    assert infer_resnet_arch(_resnet(arch).state_dict()) == arch


@pytest.mark.parametrize("save_as", ["state_dict", "wrapped", "dataparallel", "full"])
@pytest.mark.parametrize("head", ["linear", "dropout", "mlp"])
def test_load_and_predict_matches_original(tmp_path, save_as, head):
    torch.manual_seed(0)
    original = _resnet("resnet18", head)
    path = tmp_path / "m.pth"
    sd = original.state_dict()
    if save_as == "state_dict":
        torch.save(sd, path)
    elif save_as == "wrapped":
        torch.save({"epoch": 9, "model_state_dict": sd}, path)
    elif save_as == "dataparallel":
        torch.save({f"module.{k}": v for k, v in sd.items()}, path)
    else:
        torch.save(original, path)

    clf = Classifier(ModelSpec(name="t", path=str(path)))
    image = Image.new("RGB", (256, 256), (90, 140, 60))
    preds = clf.predict(image, top_k=3)

    assert len(preds) == 3 and all(c in UC_MERCED_CLASSES for c in preds)
    with torch.no_grad():
        expected = torch.softmax(original(clf.transform(image).unsqueeze(0)), 1)[0]
    top = expected.argmax().item()
    assert list(preds)[0] == UC_MERCED_CLASSES[top]
    assert preds[UC_MERCED_CLASSES[top]] == pytest.approx(expected[top].item(), rel=1e-4)


def test_class_count_mismatch_is_reported(tmp_path):
    m = models.resnet18(weights=None)
    m.fc = nn.Linear(512, 10)
    torch.save(m.state_dict(), tmp_path / "m.pth")
    with pytest.raises(ValueError, match="10 outputs"):
        Classifier(ModelSpec(name="t", path=str(tmp_path / "m.pth")))


def test_load_specs_resolves_relative_paths(tmp_path):
    (tmp_path / "models.json").write_text(json.dumps(
        {"models": [{"name": "a", "path": "weights/a.pth", "arch": "resnet50"}]}))
    [spec] = load_specs(tmp_path / "models.json")
    assert spec.path == str(tmp_path / "weights" / "a.pth")
    assert spec.arch == "resnet50" and spec.classes == UC_MERCED_CLASSES


def test_simple_cnn_from_scratch_layout(tmp_path):
    from landuse.model import SimpleCNN
    torch.manual_seed(0)
    # Same shapes as Richard's from-scratch checkpoint: 224px input -> 16*53*53 = 44944
    original = SimpleCNN(6, 16, 5, 120, 84, 16 * 53 * 53, N).eval()
    torch.save(original.state_dict(), tmp_path / "s.pth")
    clf = Classifier(ModelSpec(name="s", path=str(tmp_path / "s.pth"), input_size=128))
    assert clf.spec.input_size == 224
    image = Image.new("RGB", (256, 256), (40, 80, 160))
    preds = clf.predict(image)
    with torch.no_grad():
        expected = torch.softmax(original(clf.transform(image).unsqueeze(0)), 1)[0]
    top = expected.argmax().item()
    assert preds[UC_MERCED_CLASSES[top]] == pytest.approx(expected[top].item(), rel=1e-4)
