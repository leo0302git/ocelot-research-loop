# OCELOT research context for the agent

## Objective and protocol

- Detect BC and TC cell centers in the 1024×1024 cell image. The official scorer matches same-class points within 15 pixels and averages class F1.
- Train on the 400-image train split and select variants on the 137-image validation split. Keep the 126-image test split untouched until the final model is frozen.
- Published SegFormer work reports 0.6939 test mF1 for cell-only, 0.7066 for a basic joint cell+tissue model, and 0.7262 after further optimization. These are test results and are not directly interchangeable with our validation score.
- Our strongest cell-only candidate currently reaches validation mF1 0.5842 (BC 0.4859, TC 0.6825). Threshold search, longer training, wider channels, dilated convolution, and a global-context branch have been tried. A deeper U-Net was rejected.

## Research directions

The proposal emphasizes pretrained cellular features and tissue context. The cited SegFormer study found that tissue predictions, cell-loss weighting, quality filtering, and test-time augmentation can help. The current trainer now exposes an aligned tissue-context crop as three extra channels when `tissue_context` is enabled. It also accepts a candidate-defined `build_loss` hook. Test one causal change at a time and inspect both BC and TC; a gain from a new threshold alone does not show that the learned representation improved.

The published MUSE ViT-S/16 teacher weights are prepared locally. `from pretrained.muse import build_vit_small` loads the encoder; see `pretrained/README.md`. Its patch tokens can become a dense feature grid. A frozen-encoder pilot is a practical first comparison before full fine-tuning on this Mac.

References: `../../proposal.pdf`, `../../references/SegFormer_OCELOT_Saether_2024.pdf`, and `../../ocelot23algo-ori/evaluation/eval.py`.
