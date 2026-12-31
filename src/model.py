"""The network, the same for satellite photos and 2D maps: one model is trained for each.

It starts from ImageNet weights: it can already see shapes and textures, but knows no circuit.
"""
import numpy as np
import torch
from torch import nn
from torchvision.models import ConvNeXt_Tiny_Weights, convnext_tiny

from config import F1_2026, MODELS

KINDS = ("satellite", "2d")
LAP = 50                         # the lap is cut into parts of 2 %, to say which ones are in view


class CircuitNet(nn.Module):
    """Images → scores of:
    - the 24 circuits;
    - "only a portion";
    - "an image of my kind";
    - "this part of the lap is in view", for the LAP parts of each circuit.
    """

    def __init__(self, imagenet=False):
        super().__init__()
        self.net = convnext_tiny(weights=ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if imagenet else None,
                                 stochastic_depth_prob=0.2)
        self.net.classifier[2] = nn.Linear(768, len(F1_2026) * (1 + LAP) + 2)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1) * 255)
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1) * 255)

    def forward(self, x):
        """x: uint8 images (N, 3, SIZE, SIZE)."""
        out = self.net((x.float() - self.mean) / self.std)
        n = len(F1_2026)
        return out[:, :n], out[:, n], out[:, n + 1], out[:, n + 2:].view(-1, n, LAP)


def device():
    return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


def to_tensor(img: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1)))


def load(kind, dev, folder=MODELS):
    model = CircuitNet()
    model.load_state_dict(torch.load(folder / f"{kind}.pt", map_location="cpu"))
    return model.to(dev).eval()
