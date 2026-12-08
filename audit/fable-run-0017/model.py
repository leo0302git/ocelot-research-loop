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
    def __init__(self, width, in_channels=3):
        super().__init__()
        self.enc1 = block(in_channels, width)
        self.enc2 = block(width, width * 2)
        self.middle = block(width * 2, width * 4, dilation=2)
        self.muse = build_vit_small()
        self.muse.requires_grad_(False)
        for layer in list(self.muse.blocks)[-4:]:
            for parameter in layer.parameters():
                parameter.requires_grad_(True)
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
        self.class_bias = nn.Parameter(torch.zeros(2))
        self.pool = nn.MaxPool2d(2)

    def forward(self, image):
        a = self.enc1(image)
        b = self.enc2(self.pool(a))
        x = self.middle(self.pool(b))
        rgb = image[:, :3]
        muse_image = (rgb - self.muse_mean) / self.muse_std
        height, width = image.shape[-2:]
        muse_image = F.interpolate(muse_image, size=(max(16, height // 16 * 16), max(16, width // 16 * 16)), mode="bilinear", align_corners=False)
        tokens = torch.stack(self.muse.get_intermediate_layers(muse_image, n=4)).mean(dim=0)[:, 1:]
        features = tokens.transpose(1, 2).reshape(image.shape[0], 384, muse_image.shape[-2] // 16, muse_image.shape[-1] // 16)
        features = F.interpolate(self.muse_projection(features), size=x.shape[-2:], mode="bilinear", align_corners=False)
        x = x + features
        x = x + self.context(x)
        x = self.dec2(torch.cat([F.interpolate(x, size=b.shape[-2:], mode="bilinear", align_corners=False), b], dim=1))
        x = self.dec1(torch.cat([F.interpolate(x, size=a.shape[-2:], mode="bilinear", align_corners=False), a], dim=1))
        return self.head(x) + self.class_bias.view(1, 2, 1, 1)


def augment(image, target, tissue_mask):
    """Random 90-degree rotation, matching the flip ensembling used at inference."""
    turns = random.randrange(4)
    if turns:
        image = np.rot90(image, turns, axes=(0, 1))
        target = np.rot90(target, turns, axes=(1, 2))
        if tissue_mask is not None:
            tissue_mask = np.rot90(tissue_mask, turns, axes=(0, 1))
    return image, target, tissue_mask



def build_model(config):
    in_channels = 6 if config.get("tissue_context", False) else 3
    return SmallUNet(config["width"], in_channels)


def build_optimizer(model, config):
    backbone = [p for p in model.muse.parameters() if p.requires_grad]
    head = [p for p in model.parameters() if p.requires_grad and not any(p is q for q in backbone)]
    return torch.optim.AdamW([
        {"params": backbone, "lr": config["learning_rate"] * 0.1},
        {"params": head, "lr": config["learning_rate"]},
    ])


def build_loss(config, device):
    cross_weight = config.get("cross_suppression_weight", 0.5)

    def loss(logits, target):
        positive = config["pos_weight"] * target * F.softplus(-logits)
        negative = (1 - target) * logits.sigmoid().square() * F.softplus(logits)
        base = (positive + negative).mean()
        bc_logit, tc_logit = logits[:, 0], logits[:, 1]
        bc_target, tc_target = target[:, 0], target[:, 1]
        tc_only = (tc_target > 0.5) & (bc_target < 0.1)
        cross = (F.softplus(bc_logit) * tc_only).sum() / tc_only.sum().clamp_min(1)
        return base + cross_weight * cross

    return loss
