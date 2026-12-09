"""HOSPI phase 3, B01-B04 single-view source models: the BP1 supervised baselines retrained on UFG-SIC TopCam only.

Same backbone, head, preprocessing (letterbox), augmentation, optimiser, schedule, epochs candidates, seeds and selection
rule as bp1/supervised.py (configs/benchmark_phase1/protocol.yaml); the only change is the input: one TopCam image
instead of the TopCam + SideView pair, logits = head(backbone(image)). The BP1 training and prediction functions are
reused unchanged through the pair interface: each item carries its single image in both slots and the model ignores
the second slot (no backbone pass on it).
"""
from __future__ import annotations

from pathlib import Path

import torch.nn as nn

from ..bp1 import supervised as S


class SingleViewClassifier(nn.Module):
    def __init__(self, backbone, dim: int, n_classes: int):
        super().__init__()
        self.backbone = backbone
        self.head = nn.Linear(dim, n_classes)

    def fused(self, x, _unused=None):
        return self.backbone(x)

    def forward(self, x, _unused=None):
        return self.head(self.backbone(x))


def new_model(backbone: str, n_classes: int, size: int, pretrained: bool):
    bb, dim, info = S.make_backbone(backbone, pretrained, size)
    return SingleViewClassifier(bb, dim, n_classes), info


def load_single(items: list[dict], dataset_root: Path, size: int) -> list[dict]:
    """items: {sample_id, image, label}; the letterboxed image is kept once and referenced by both pair slots."""
    from PIL import Image
    out = []
    for it in items:
        with Image.open(Path(dataset_root) / it["image"]) as im:
            im.load()
            v = S.letterbox(im, size)
        out.append({**it, "images": [v, v]})
    return out


class LegacySingleView(nn.Module):
    """The frozen BP1 dual-view model applied to one image (DualViewClassifier.forward_single: the image stands in for
    both views). Optional legacy transfer control only, never a primary B01-B04 result."""

    def __init__(self, dual):
        super().__init__()
        self.dual = dual
        self.backbone, self.head = dual.backbone, dual.head

    def forward(self, x, _unused=None):
        return self.dual.forward_single(x)
