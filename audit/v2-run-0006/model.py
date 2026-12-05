"""Small cell-only heatmap model. The research agent may replace this model."""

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
    def __init__(self, width):
        super().__init__()
        self.enc1 = block(3, width)
        self.enc2 = block(width, width * 2)
        self.middle = block(width * 2, width * 4, dilation=2)
        self.tissue_encoder = nn.Sequential(
            nn.AvgPool2d(4),
            block(3, width),
            block(width, width * 2),
        )
        self.tissue_head = nn.Conv2d(width * 2, 2, 1)
        self.tissue_projection = nn.Conv2d(width * 2, width * 4, 1)
        self.muse = build_vit_small()
        self.muse.requires_grad_(False)
        self.muse_projection = nn.Conv2d(384, width * 4, 3, padding=1)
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
        self.pool = nn.MaxPool2d(2)

    def forward(self, image):
        cell = image[:, :3]
        tissue_features = self.tissue_encoder(image[:, 3:])
        tissue_logits = F.interpolate(self.tissue_head(tissue_features), size=image.shape[-2:], mode="bilinear", align_corners=False)
        tissue_height, tissue_width = tissue_features.shape[-2:]
        aligned_tissue = tissue_features[:, :, tissue_height // 4:tissue_height - tissue_height // 4, tissue_width // 4:tissue_width - tissue_width // 4]
        a = self.enc1(cell)
        b = self.enc2(self.pool(a))
        x = self.middle(self.pool(b))
        muse_image = (cell - self.muse_mean) / self.muse_std
        height, width = image.shape[-2:]
        muse_image = F.interpolate(muse_image, size=(max(16, height // 16 * 16), max(16, width // 16 * 16)), mode="bilinear", align_corners=False)
        with torch.no_grad():
            tokens = torch.stack(self.muse.get_intermediate_layers(muse_image, n=4)).mean(dim=0)[:, 1:]
        features = tokens.transpose(1, 2).reshape(image.shape[0], 384, muse_image.shape[-2] // 16, muse_image.shape[-1] // 16)
        features = F.interpolate(self.muse_projection(features), size=x.shape[-2:], mode="bilinear", align_corners=False)
        x = x + features + F.interpolate(self.tissue_projection(aligned_tissue), size=x.shape[-2:], mode="bilinear", align_corners=False)
        x = x + self.context(x)
        x = self.dec2(torch.cat([F.interpolate(x, size=b.shape[-2:], mode="bilinear", align_corners=False), b], dim=1))
        x = self.dec1(torch.cat([F.interpolate(x, size=a.shape[-2:], mode="bilinear", align_corners=False), a], dim=1))
        return self.head(x), tissue_logits


def build_model(config):
    return SmallUNet(config["width"])


def augment(image, target, tissue_mask):
    if random.getrandbits(1):
        image = np.rot90(image, axes=(0, 1))
        target = np.rot90(target, axes=(1, 2))
        if tissue_mask is not None:
            tissue_mask = np.rot90(tissue_mask, axes=(0, 1))
    return image, target, tissue_mask


def build_loss(config, device):
    def loss(logits, target):
        positive = config["pos_weight"] * target * F.softplus(-logits)
        negative = (1 - target) * logits.sigmoid().square() * F.softplus(logits)
        return (positive + negative).mean()

    return loss
