"""Shared model code (needs torch). Positive class = 'ulcer'."""
import torch
from torch import nn
from torchvision import models, transforms as T

CLASSES = ["healthy", "ulcer"]          # ImageFolder sorts alphabetically -> healthy=0, ulcer=1
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def build_model(pretrained: bool = True) -> nn.Module:
    w = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
    m = models.mobilenet_v3_small(weights=w)
    m.classifier[3] = nn.Linear(m.classifier[3].in_features, 1)   # single logit
    return m


def eval_transform(size: int):
    return T.Compose([T.Resize((size, size)), T.ToTensor(), T.Normalize(MEAN, STD)])


def train_transform(size: int):
    # No hue jitter on purpose: colour (redness) carries clinical signal.
    return T.Compose([T.Resize((size, size)), T.RandomHorizontalFlip(), T.RandomRotation(10),
                      T.ColorJitter(brightness=0.2, contrast=0.2), T.ToTensor(),
                      T.Normalize(MEAN, STD)])


def save_checkpoint(path, model, size, threshold, extra=None):
    torch.save({"state_dict": model.state_dict(), "size": size, "threshold": threshold,
                "arch": "mobilenet_v3_small", "classes": CLASSES, **(extra or {})}, path)


def load_checkpoint(path):
    ck = torch.load(path, map_location="cpu")
    m = build_model(pretrained=False)
    m.load_state_dict(ck["state_dict"])
    return m.eval(), ck
