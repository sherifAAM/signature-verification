"""Embedding CNN: one preprocessed signature in, one L2-normalised vector out.

    input  (N, 1, H, W) float32 in [0, 1], exactly what data/preprocess.py returns
           (ink bright on a black background)
    output (N, emb_dim) float32, unit length; compare two signatures with
           cosine distance 1 - <a, b>

Input normalisation is done INSIDE the model, so the exported ONNX file takes
the preprocessing output as it is and the app has one step less to mirror.

Backbones (ImageNet-pretrained in training, random in unit tests):
  mobilenet_v3_small  ~1.5M parameters in the feature extractor (main model)
  resnet18            ~11M parameters (comparison, experiment E3)
The first convolution is converted to 1 input channel by summing its RGB
weights, which keeps the pretrained filters' response to a gray image.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

# Gray-level statistics of ImageNet (mean/std of the RGB means), used because the
# pretrained filters were trained on inputs normalised this way.
GRAY_MEAN = 0.449
GRAY_STD = 0.226


def _to_one_channel(conv: nn.Conv2d) -> nn.Conv2d:
    new = nn.Conv2d(1, conv.out_channels, conv.kernel_size, conv.stride, conv.padding,
                    conv.dilation, conv.groups, conv.bias is not None)
    with torch.no_grad():
        new.weight.copy_(conv.weight.sum(dim=1, keepdim=True))
        if conv.bias is not None:
            new.bias.copy_(conv.bias)
    return new


def build_backbone(name: str, pretrained: bool) -> tuple[nn.Module, int]:
    """Return (feature extractor producing (N, C, h, w), C)."""
    if name == "mobilenet_v3_small":
        weights = torchvision.models.MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
        net = torchvision.models.mobilenet_v3_small(weights=weights)
        net.features[0][0] = _to_one_channel(net.features[0][0])
        return net.features, net.features[-1].out_channels  # 576
    if name == "resnet18":
        weights = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        net = torchvision.models.resnet18(weights=weights)
        net.conv1 = _to_one_channel(net.conv1)
        body = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool,
                             net.layer1, net.layer2, net.layer3, net.layer4)
        return body, 512
    raise ValueError(f"Unknown backbone {name!r}")


class SignatureEmbedder(nn.Module):
    def __init__(self, backbone: str = "mobilenet_v3_small", emb_dim: int = 128,
                 pretrained: bool = True, dropout: float = 0.0):
        super().__init__()
        self.backbone, channels = build_backbone(backbone, pretrained)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(channels, emb_dim)
        self.emb_dim = emb_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = (x - GRAY_MEAN) / GRAY_STD
        f = self.pool(self.backbone(x)).flatten(1)
        z = self.head(self.dropout(f))
        return F.normalize(z.float(), dim=1)


def build_model(cfg: dict, pretrained: bool | None = None) -> SignatureEmbedder:
    """cfg is the `model` section of a training config."""
    return SignatureEmbedder(
        backbone=cfg.get("backbone", "mobilenet_v3_small"),
        emb_dim=cfg.get("emb_dim", 128),
        pretrained=cfg.get("pretrained", True) if pretrained is None else pretrained,
        dropout=cfg.get("dropout", 0.0),
    )


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
