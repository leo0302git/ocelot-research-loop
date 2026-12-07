"""Small cell-only heatmap model. The research agent may replace this model."""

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
    def __init__(self, width, muse_trainable_blocks=0):
        super().__init__()
        self.muse_trainable_blocks = muse_trainable_blocks
        self.enc1 = block(3, width)
        self.enc2 = block(width, width * 2)
        self.middle = block(width * 2, width * 4, dilation=2)
        self.muse = build_vit_small()
        self.muse.requires_grad_(False)
        if muse_trainable_blocks:
            self.muse.blocks[-muse_trainable_blocks:].requires_grad_(True)
            self.muse.norm.requires_grad_(True)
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
        self.head = nn.Conv2d(width, 3, 1)
        self.pool = nn.MaxPool2d(2)

    def muse_features(self, image):
        muse_image = (image - self.muse_mean) / self.muse_std
        height, width = image.shape[-2:]
        muse_image = F.interpolate(muse_image, size=(max(16, height // 16 * 16), max(16, width // 16 * 16)), mode="bilinear", align_corners=False)
        depth = len(self.muse.blocks)
        frozen = depth - self.muse_trainable_blocks
        outputs = []
        with torch.no_grad():
            x = self.muse.prepare_tokens(muse_image)
            for i in range(frozen):
                x = self.muse.blocks[i](x)
                if depth - i <= 4:
                    outputs.append(self.muse.norm(x))
        for i in range(frozen, depth):
            x = self.muse.blocks[i](x)
            if depth - i <= 4:
                outputs.append(self.muse.norm(x))
        tokens = torch.stack(outputs).mean(dim=0)[:, 1:]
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
        head = self.head(x)
        log_prob = (F.logsigmoid(head[:, :1]) + F.log_softmax(head[:, 1:], dim=1)).clamp(max=-1e-6)
        cell_logits = log_prob - torch.log(-torch.expm1(log_prob))
        return cell_logits, tissue_logits


def build_model(config):
    return SmallUNet(config["width"], config.get("muse_trainable_blocks", 0))


def build_optimizer(model, config):
    muse_params = [p for p in model.muse.parameters() if p.requires_grad]
    muse_ids = {id(p) for p in muse_params}
    other_params = [p for p in model.parameters() if p.requires_grad and id(p) not in muse_ids]
    groups = [{"params": other_params, "lr": config["learning_rate"]}]
    if muse_params:
        groups.append({"params": muse_params, "lr": config["muse_learning_rate"]})
    return torch.optim.AdamW(groups, lr=config["learning_rate"])


def build_loss(config, device):
    def loss(logits, target):
        positive = config["pos_weight"] * target * F.softplus(-logits)
        negative = (1 - target) * logits.sigmoid().square() * F.softplus(logits)
        detection = (positive + negative).mean()
        log_prob = -F.softplus(-logits)
        class_logit = log_prob[:, 0] - log_prob[:, 1]
        cell = target.amax(dim=1) > 0.5
        if not cell.any():
            return detection
        class_target = (target[:, 0] >= target[:, 1]).float()
        class_loss = F.binary_cross_entropy_with_logits(class_logit[cell], class_target[cell])
        return detection + config.get("class_loss_weight", 0.0) * class_loss

    return loss
