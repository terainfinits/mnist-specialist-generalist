"""Specialist (2 heads x 1 logit) and Generalist (10 heads x 2 logits) on a shared backbone.

`cnn` is the original one-conv network (nov/84). `resnet18`/`resnet50` are torchvision ResNets
with a grayscale 3x3 stem and no maxpool (nov/88).
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .data import N_CLASSES


def make_backbone(name: str) -> tuple[nn.Module, int]:
    """Return (backbone mapping (B,1,56,56) -> (B,dim), dim)."""
    if name == "cnn":
        # 56x56 -> AvgPool 28x28 -> Conv stride 2 -> 12x12 -> AvgPool 6x6 -> Flatten(288) -> 32.
        return nn.Sequential(
            nn.AvgPool2d(2),
            nn.Conv2d(1, 8, kernel_size=5, stride=2),
            nn.Softplus(),
            nn.AvgPool2d(2),
            nn.Flatten(),
            nn.Linear(8 * 6 * 6, 32),
            nn.Softplus(),
        ), 32
    if name in ("resnet18", "resnet50"):
        from torchvision import models

        network = getattr(models, name)(weights=None)
        dim = network.fc.in_features
        network.conv1 = nn.Conv2d(1, 64, kernel_size=3, stride=1, padding=1, bias=False)
        network.maxpool = nn.Identity()
        network.fc = nn.Identity()
        return network, dim
    raise ValueError(f"Unknown backbone {name!r}; use 'cnn', 'resnet18' or 'resnet50'.")


class Specialist(nn.Module):
    """One class vs rest. Output (B,2): logit 'kelas hadir', logit 'kelas tidak hadir'."""

    def __init__(self, backbone: str = "cnn"):
        super().__init__()
        self.arch = backbone
        self.backbone, dim = make_backbone(backbone)
        self.heads = nn.ModuleList([nn.Linear(dim, 1), nn.Linear(dim, 1)])

    def forward(self, x):
        features = self.backbone(x)
        return torch.cat([head(features) for head in self.heads], dim=1)


class Generalist(Specialist):
    """Multi-label over 10 classes. Output (B,10,2): (hadir, tidak hadir) logits per class."""

    def __init__(self, backbone: str = "cnn"):
        # The reference notebook subclassed Specialist, so two specialist heads are created and
        # then replaced. Keeping that preserves the random-init stream (exact reproducibility).
        super().__init__(backbone)
        dim = self.heads[0].in_features
        self.heads = nn.ModuleList(nn.Linear(dim, 2) for _ in range(N_CLASSES))

    def forward(self, x):
        features = self.backbone(x)
        return torch.stack([head(features) for head in self.heads], dim=1)
