"""
Model architectures the sorter can use. train.py, infer.py and export_onnx.py
all build models through create() so a checkpoint's "arch" field is enough to
rebuild it. Every entry has a .features stack (used for partial fine-tuning)
and a .classifier ending in a Linear layer (replaced with a 4-class head).
"""
import torch.nn as nn
from torchvision import models

ARCHS = {
    "mobilenet_v2": (models.mobilenet_v2, models.MobileNet_V2_Weights.IMAGENET1K_V2),
    "mobilenet_v3_large": (models.mobilenet_v3_large, models.MobileNet_V3_Large_Weights.IMAGENET1K_V2),
    "efficientnet_b0": (models.efficientnet_b0, models.EfficientNet_B0_Weights.IMAGENET1K_V1),
    "efficientnet_b2": (models.efficientnet_b2, models.EfficientNet_B2_Weights.IMAGENET1K_V1),
}


def create(arch: str, num_classes: int, pretrained: bool) -> nn.Module:
    if arch not in ARCHS:
        raise ValueError(f"unknown arch {arch!r}, choose from {sorted(ARCHS)}")
    ctor, weights = ARCHS[arch]
    model = ctor(weights=weights if pretrained else None)
    # Replace the last Linear layer of the classifier with a new head.
    idx = max(i for i, m in enumerate(model.classifier) if isinstance(m, nn.Linear))
    model.classifier[idx] = nn.Linear(model.classifier[idx].in_features, num_classes)
    return model
