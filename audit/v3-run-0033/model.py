"""Small cell-only heatmap model. The research agent may replace this model."""

import math
import random

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from pretrained.muse import build_vit_small


def block(in_channels, out_channels, dilation=1):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=dilation, dilation=dilation),
        nn.GroupNorm(4, out_channels),
        nn.SiLU(),
        nn.Conv2d(out_channels, out_channels, 3, padding=dilation, dilation=dilation),
        nn.GroupNorm(4, out_channels),
        nn.SiLU(),
    )


class SmallUNet(nn.Module):
    def __init__(self, width, tissue_context=False, tissue_aux=False):
        super().__init__()
        self.tissue_aux = tissue_aux
        self.enc1 = block(6 if tissue_context else 3, width)
        self.enc2 = block(width, width * 2)
        self.middle = block(width * 2, width * 4, dilation=2)
        self.muse = build_vit_small()
        self.muse.requires_grad_(False)
        self.muse_projection = nn.Conv2d(384, width * 4, 1)
        self.register_buffer("muse_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("muse_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        self.context = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(width * 4, width * 4, 1),
            nn.SiLU(),
        )
        self.dec2 = block(width * 6, width * 2)
        self.dec1 = block(width * 3, width)
        self.head = nn.Conv2d(width, 2, 1)
        self.tissue_head = nn.Conv2d(width, 2, 1) if tissue_aux else None
        self.pool = nn.MaxPool2d(2)

    def forward(self, image):
        output = self._forward_view(image)
        if self.training:
            return output
        logits, tissue_logits = output if self.tissue_aux else (output, None)
        transposed_output = self._forward_view(image.transpose(-1, -2).contiguous())
        transposed_logits = (transposed_output[0] if self.tissue_aux else transposed_output)
        transposed_logits = transposed_logits.transpose(-1, -2)
        scores = (logits.sigmoid() + transposed_logits.sigmoid()) * 0.5
        logits = torch.logit(scores, eps=1e-7)
        if self.tissue_aux:
            transposed_tissue = transposed_output[1].transpose(-1, -2)
            tissue_logits = (tissue_logits + transposed_tissue) * 0.5
            return logits, tissue_logits
        return logits

    def _forward_view(self, image):
        a = self.enc1(image)
        b = self.enc2(self.pool(a))
        x = self.middle(self.pool(b))
        muse_image = (image[:, :3] - self.muse_mean) / self.muse_std
        height, width = image.shape[-2:]
        muse_image = F.interpolate(muse_image, size=(max(16, height // 16 * 16), max(16, width // 16 * 16)), mode="bilinear", align_corners=False)
        with torch.no_grad():
            tokens = torch.stack(self.muse.get_intermediate_layers(muse_image, n=4)).mean(dim=0)[:, 1:]
        features = tokens.transpose(1, 2).reshape(image.shape[0], 384, muse_image.shape[-2] // 16, muse_image.shape[-1] // 16)
        features = F.interpolate(self.muse_projection(features), size=x.shape[-2:], mode="bilinear", align_corners=False)
        x = x + features
        x = x + self.context(x)
        x = self.dec2(torch.cat([F.interpolate(x, size=b.shape[-2:], mode="bilinear", align_corners=False), b], dim=1))
        x = self.dec1(torch.cat([F.interpolate(x, size=a.shape[-2:], mode="bilinear", align_corners=False), a], dim=1))
        logits = self.head(x)
        if not self.training:
            logits = logits + logits.new_tensor([0.15, math.log(12 / 7)]).view(1, 2, 1, 1)
        if self.tissue_aux:
            return logits, self.tissue_head(x)
        return logits


def build_model(config):
    return SmallUNet(config["width"], config.get("tissue_context", False),
                     config.get("tissue_aux", False))


def augment(image, target, tissue_mask):
    turns = random.randrange(4)
    image = np.rot90(image, turns, axes=(0, 1))
    target = np.rot90(target, turns, axes=(1, 2))
    if tissue_mask is not None:
        tissue_mask = np.rot90(tissue_mask, turns, axes=(0, 1))
    return image, target, tissue_mask


def build_loss(config, device):
    def loss(logits, target):
        positive = config["pos_weight"] * target * F.softplus(-logits)
        negative = (1 - target) * logits.sigmoid().square() * F.softplus(logits)
        return (positive + negative).mean()

    return loss
