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
        self.tissue_encoder = nn.Sequential(
            nn.Conv2d(384, width * 4, 3, padding=1),
            nn.GroupNorm(4, width * 4),
            nn.SiLU(),
        )
        self.tissue_head = nn.Conv2d(width * 4, 2, 1)
        self.tissue_projection = nn.Conv2d(width * 4 + 2, width * 4, 1)
        self.dec2 = block(width * 6, width * 2)
        self.dec1 = block(width * 3, width)
        self.head = nn.Conv2d(width, 2, 1)
        self.pool = nn.MaxPool2d(2)

    def muse_features(self, image):
        muse_image = (image - self.muse_mean) / self.muse_std
        height, width = image.shape[-2:]
        muse_image = F.interpolate(muse_image, size=(max(16, height // 16 * 16), max(16, width // 16 * 16)), mode="bilinear", align_corners=False)
        with torch.no_grad():
            tokens = torch.stack(self.muse.get_intermediate_layers(muse_image, n=4)).mean(dim=0)[:, 1:]
        return tokens.transpose(1, 2).reshape(image.shape[0], 384, muse_image.shape[-2] // 16, muse_image.shape[-1] // 16)

    def forward(self, inputs):
        image, tissue = inputs[:, :3], inputs[:, 3:6]
        a = self.enc1(image)
        b = self.enc2(self.pool(a))
        x = self.middle(self.pool(b))
        features = self.muse_features(image)
        features = F.interpolate(self.muse_projection(features), size=x.shape[-2:], mode="bilinear", align_corners=False)
        x = x + features
        tissue_features = self.tissue_encoder(self.muse_features(tissue))
        tissue_logits = self.tissue_head(tissue_features)
        grid_h, grid_w = tissue_features.shape[-2:]
        center = torch.cat([tissue_features, tissue_logits], dim=1)[:, :, grid_h // 4:grid_h - grid_h // 4, grid_w // 4:grid_w - grid_w // 4]
        x = x + F.interpolate(self.tissue_projection(center), size=x.shape[-2:], mode="bilinear", align_corners=False)
        x = x + self.context(x)
        x = self.dec2(torch.cat([F.interpolate(x, size=b.shape[-2:], mode="bilinear", align_corners=False), b], dim=1))
        x = self.dec1(torch.cat([F.interpolate(x, size=a.shape[-2:], mode="bilinear", align_corners=False), a], dim=1))
        tissue_logits = F.interpolate(tissue_logits, size=inputs.shape[-2:], mode="bilinear", align_corners=False)
        return self.head(x), tissue_logits


def augment(image, target, tissue_mask):
    turns = random.randrange(4)
    if turns:
        image = np.rot90(image, turns).copy()
        target = np.rot90(target, turns, axes=(1, 2)).copy()
        if tissue_mask is not None:
            tissue_mask = np.rot90(tissue_mask, turns).copy()
    if random.getrandbits(1):
        image = image[:, ::-1].copy()
        target = target[:, :, ::-1].copy()
        if tissue_mask is not None:
            tissue_mask = tissue_mask[:, ::-1].copy()
    if random.getrandbits(1):
        image = image[::-1].copy()
        target = target[:, ::-1].copy()
        if tissue_mask is not None:
            tissue_mask = tissue_mask[::-1].copy()
    gain = random.uniform(0.9, 1.1)
    bias = random.uniform(-0.05, 0.05)
    image[:, :, :3] = np.clip(image[:, :, :3] * gain + bias, 0, 1)
    return image, target, tissue_mask


def build_model(config):
    return SmallUNet(config["width"])


def build_loss(config, device):
    def loss(logits, target):
        positive = config["pos_weight"] * target * F.softplus(-logits)
        negative = (1 - target) * logits.sigmoid().square() * F.softplus(logits)
        return (positive + negative).mean()

    return loss
