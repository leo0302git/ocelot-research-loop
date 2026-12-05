# MUSE ViT-S/16 encoder

`dino_vision_transformer.py` is copied from [Alibaba DAMO Academy's MUSE repository](https://github.com/alibaba-damo-academy/MUSE), commit `d4e3c0a75960c59e5835fb7c86c82ee851b6e7f9`, under the included Apache 2.0 license. The published teacher checkpoint is hosted on [Hugging Face](https://huggingface.co/Alibaba-DAMO-Academy/MUSE/blob/main/vit_s_16-224.pth).

Run `.venv/bin/python research/pretrained/prepare_weights.py` from `cowork/` to download the 1.2 GB checkpoint, verify SHA-256, and extract the 21.7M-parameter teacher encoder to `research/weights/muse_vit_s_encoder.pt`. Both weight files stay local. In candidate models, use `from pretrained.muse import build_vit_small`; the returned model exposes `get_intermediate_layers` for dense feature maps.
