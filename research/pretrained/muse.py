"""Load the published MUSE ViT-S/16 encoder for local experiments."""

from pathlib import Path

import torch

from .dino_vision_transformer import vit_small


WEIGHTS = Path(__file__).resolve().parents[1] / "weights/muse_vit_s_encoder.pt"


def build_vit_small():
    if not WEIGHTS.exists():
        raise FileNotFoundError(f"Missing {WEIGHTS}; run research/pretrained/prepare_weights.py")
    model = vit_small(patch_size=16, img_size=[224], num_classes=0)
    model.load_state_dict(torch.load(WEIGHTS, map_location="cpu", weights_only=True))
    return model
