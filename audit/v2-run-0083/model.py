"""Small cell-only heatmap model. The research agent may replace this model."""

import random
import math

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


class TissueStatsPool(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.spread_weight = nn.Parameter(torch.zeros(1, channels, 1, 1))
        self.attention = nn.Conv2d(channels, 1, 1)
        nn.init.zeros_(self.attention.weight)
        nn.init.zeros_(self.attention.bias)

    def forward(self, features):
        weights = self.attention(features).flatten(2).softmax(dim=-1).view(features.shape[0], 1, *features.shape[-2:])
        mean = (features * weights).sum(dim=(-2, -1), keepdim=True)
        variance = ((features - mean).square() * weights).sum(dim=(-2, -1), keepdim=True)
        return mean + self.spread_weight * (variance + 1e-6).sqrt()


class SmallUNet(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.enc1 = block(3, width)
        self.enc2 = block(width, width * 2)
        self.middle = block(width * 2, width * 4, dilation=2)
        self.muse = build_vit_small()
        self.muse.requires_grad_(False)
        for transformer_block in self.muse.blocks[-3:]:
            transformer_block.requires_grad_(True)
        self.muse_layer_weights = nn.Parameter(torch.zeros(4))
        self.muse_projection = nn.Conv2d(384, width * 4, 3, padding=1)
        self.muse_dec2_projection = nn.Conv2d(384, width * 2, 1)
        nn.init.zeros_(self.muse_dec2_projection.weight)
        nn.init.zeros_(self.muse_dec2_projection.bias)
        self.tissue_context = nn.Sequential(
            nn.AdaptiveAvgPool2d(32),
            block(3, width),
            nn.AvgPool2d(2),
            block(width, width * 2),
            TissueStatsPool(width * 2),
            nn.Conv2d(width * 2, width * 4, 1),
        )
        nn.init.zeros_(self.tissue_context[-1].weight)
        nn.init.zeros_(self.tissue_context[-1].bias)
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
        tissue_context = self.tissue_context(image[:, 3:])
        image = image[:, :3]
        a = self.enc1(image)
        b = self.enc2(self.pool(a))
        x = self.middle(self.pool(b))
        muse_image = (image - self.muse_mean) / self.muse_std
        height, width = image.shape[-2:]
        muse_image = F.interpolate(muse_image, size=(max(16, height // 16 * 16), max(16, width // 16 * 16)), mode="bilinear", align_corners=False)
        layers = torch.stack(self.muse.get_intermediate_layers(muse_image, n=4))[:, :, 1:]
        tokens = (layers * self.muse_layer_weights.softmax(dim=0).view(4, 1, 1, 1)).sum(dim=0)
        features = tokens.transpose(1, 2).reshape(image.shape[0], 384, muse_image.shape[-2] // 16, muse_image.shape[-1] // 16)
        muse_dec2 = F.interpolate(self.muse_dec2_projection(features), size=b.shape[-2:], mode="bilinear", align_corners=False)
        features = F.interpolate(self.muse_projection(features), size=x.shape[-2:], mode="bilinear", align_corners=False)
        x = x + features + tissue_context
        x = x + self.context(x)
        x = self.dec2(torch.cat([F.interpolate(x, size=b.shape[-2:], mode="bilinear", align_corners=False), b], dim=1))
        x = x + muse_dec2
        x = self.dec1(torch.cat([F.interpolate(x, size=a.shape[-2:], mode="bilinear", align_corners=False), a], dim=1))
        return self.head(x)


def build_model(config):
    return SmallUNet(config["width"])


def build_optimizer(model, config):
    encoder_parameters = [parameter for block in model.muse.blocks[-3:]
                          for parameter in block.parameters()]
    encoder_parameter_ids = {id(parameter) for parameter in encoder_parameters}
    task_parameters = [parameter for parameter in model.parameters()
                       if parameter.requires_grad and id(parameter) not in encoder_parameter_ids]
    return torch.optim.AdamW([
        {"params": task_parameters, "lr": config["learning_rate"]},
        {"params": encoder_parameters, "lr": config["learning_rate"] * 0.02},
    ])


def augment(image, target, tissue_mask):
    if random.getrandbits(1):
        image = np.rot90(image, axes=(0, 1))
        target = np.rot90(target, axes=(1, 2))
        if tissue_mask is not None:
            tissue_mask = np.rot90(tissue_mask, axes=(0, 1))
    if random.getrandbits(1):
        saturation = random.uniform(0.8, 1.2)
        image = image.copy()
        for start in range(0, image.shape[-1], 3):
            rgb = image[..., start:start + 3]
            gray = (rgb * np.array([0.299, 0.587, 0.114], dtype=rgb.dtype)).sum(axis=-1, keepdims=True)
            image[..., start:start + 3] = np.clip(gray + saturation * (rgb - gray), 0, 1)
    if random.getrandbits(1):
        angle = random.uniform(-0.12, 0.12)
        cosine, sine = math.cos(angle), math.sin(angle)
        rgb_to_yiq = np.array([[0.299, 0.587, 0.114], [0.596, -0.274, -0.322],
                               [0.211, -0.523, 0.312]], dtype=image.dtype)
        rotation = np.array([[1, 0, 0], [0, cosine, -sine],
                             [0, sine, cosine]], dtype=image.dtype)
        transform = np.linalg.inv(rgb_to_yiq) @ rotation @ rgb_to_yiq
        image = image.copy()
        for start in range(0, image.shape[-1], 3):
            image[..., start:start + 3] = np.clip(image[..., start:start + 3] @ transform.T, 0, 1)
    return image, target, tissue_mask


def build_loss(config, device):
    def loss(logits, target):
        positive = config["pos_weight"] * target * F.softplus(-logits)
        negative = (1 - target) * logits.sigmoid().square() * F.softplus(logits)
        return (positive + negative).mean()

    return loss
