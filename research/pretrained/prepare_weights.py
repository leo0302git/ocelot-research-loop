"""Download and extract the published MUSE ViT-S/16 teacher encoder."""

import hashlib
import urllib.request
from pathlib import Path

import torch


WEIGHTS = Path(__file__).resolve().parents[1] / "weights"
SOURCE = WEIGHTS / "vit_s_16-224.pth"
TARGET = WEIGHTS / "muse_vit_s_encoder.pt"
URL = "https://huggingface.co/Alibaba-DAMO-Academy/MUSE/resolve/main/vit_s_16-224.pth"
SHA256 = "8672a227c9ffb8daae64f530b3baaa59201310483a5732c11632d17520df361d"
PREFIX = "module.backbone.encoder.encoder."


def main():
    WEIGHTS.mkdir(parents=True, exist_ok=True)
    if not SOURCE.exists():
        urllib.request.urlretrieve(URL, SOURCE)
    with SOURCE.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    if digest != SHA256:
        raise ValueError(f"MUSE weight checksum mismatch: {digest}")
    checkpoint = torch.load(SOURCE, map_location="cpu", weights_only=False, mmap=True)
    state = {key[len(PREFIX):]: value for key, value in checkpoint["teacher"].items()
             if key.startswith(PREFIX)}
    if len(state) != 150:
        raise ValueError(f"Unexpected MUSE encoder tensor count: {len(state)}")
    temporary = TARGET.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(TARGET)
    print(f"Prepared {TARGET} from verified MUSE release")


if __name__ == "__main__":
    main()
