# OCELOT v3 candidate

- Edit only `model.py` and `config.json`. Make one testable change per iteration.
- Read `../PLAN.md`, `../context.md`, and `../experiment.py` before proposing a change.
- The fixed supervisor trains each candidate fully, selects its detection threshold on validation, then reports validation details and one aggregate test mF1.
- Use validation class, organ, and case results to diagnose errors. Use test mF1 only as a scalar check of overall progress.
- Do not seek or read test images, labels, case results, per-class scores, detailed test artifacts, or credentials.
- Keep `build_model(config)` returning a PyTorch module with two cell channels (BC and TC) at input resolution.
- Optional `augment(image, target, tissue_mask)`, `build_optimizer`, `build_scheduler`, and `build_loss` hooks follow the interfaces in `../experiment.py`.
- `tissue_context: true` adds aligned tissue RGB channels; `tissue_aux: true` requires a second two-channel tissue output.
- A verified MUSE ViT-S/16 encoder is available through `from pretrained.muse import build_vit_small`.
- Do not run full training during the agent turn. For quick syntax checks, use `PYTHONPATH=.. ../../.venv/bin/python`.
