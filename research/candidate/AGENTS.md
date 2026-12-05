# OCELOT research candidate

- Only edit `model.py` and `config.json` in this directory.
- Make one testable change per iteration. Keep `build_model(config)` returning a PyTorch module whose cell output has two channels (BC and TC) at the input image resolution.
- Read `../PLAN_v2.md` for the new search protocol. v2 screens each candidate at 8 epochs and continues promising ones to `config["epochs"]`; keep `epochs >= 8`.
- Optional `augment(image, target, tissue_mask)` in `model.py` runs after the fixed flips and returns the same three values. Apply geometric transforms consistently to all non-None arrays.
- Optional `build_optimizer(model, config)` and `build_scheduler(optimizer, config)` can change optimization. A scheduler steps once per epoch and must support `state_dict()` / `load_state_dict()`.
- Optional `config["tta_flips"] = true` averages predictions under horizontal and vertical flips at validation and final test.
- Optional `config["tissue_aux"] = true` requires `tissue_context: true` and model output `(cell_logits, tissue_logits)`, each with two channels at input resolution. Tissue labels are background=0, cancer=1, unknown=255; the fixed trainer adds cross-entropy with `config["tissue_aux_weight"]` (default 1). Cell inference uses only the first output.
- Setting `config["tissue_context"] = true` makes each input six channels: cell RGB followed by a registered tissue-context crop covering twice the cell field of view. Update the model's input layer when enabling it. Joint flips keep the channels aligned.
- To test another loss, define `build_loss(config, device)` in `model.py`; it must return a callable accepting `(logits, target)`. The trainer otherwise uses weighted BCE.
- A verified local MUSE ViT-S/16 encoder is available through `from pretrained.muse import build_vit_small`. Start with a frozen encoder when testing it; see `../pretrained/README.md`.
- Do not read or use the test split. The fixed trainer and scorer handle train and validation.
- Do not run full training in this agent turn; the supervisor runs it after your edit.
- For quick Python checks from this directory, use `PYTHONPATH=.. ../../.venv/bin/python`; the system `python3` may not have PyTorch.
- Never read, print, copy, or write API credentials or `.secrets`.
