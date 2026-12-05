# OCELOT research context for the agent

## Objective and protocol

- Detect BC and TC cell centers in the 1024×1024 cell image. The official scorer matches same-class points within 15 pixels and averages class F1.
- Train on the 400-image train split. Select a detection threshold on the 137-image validation split, then receive only the aggregate mF1 on the 126-image test split. Test mF1 may guide the next iteration; test images, labels, and detailed scores remain hidden from the agent.
- Published SegFormer work reports 0.6939 test mF1 for cell-only, 0.7066 for a basic joint cell+tissue model, and 0.7262 after further optimization. These are test results and are not directly interchangeable with our validation score.
- This v3 loop starts from the original v2 baseline configuration and keeps its own experiment history. Earlier v2 outcomes are not inherited as candidates.

## Research directions

The proposal emphasizes pretrained cellular features and tissue context. The cited SegFormer study found that tissue predictions, cell-loss weighting, quality filtering, and test-time augmentation can help. The current trainer now exposes an aligned tissue-context crop as three extra channels when `tissue_context` is enabled. It also accepts a candidate-defined `build_loss` hook. Test one causal change at a time and inspect both BC and TC; a gain from a new threshold alone does not show that the learned representation improved.

The published MUSE ViT-S/16 teacher weights are prepared locally. `from pretrained.muse import build_vit_small` loads the encoder; see `pretrained/README.md`. Its patch tokens can become a dense feature grid. A frozen-encoder pilot is a practical first comparison before full fine-tuning on this Mac.

References: `../../proposal.pdf`, `../../references/SegFormer_OCELOT_Saether_2024.pdf`, and `../../ocelot23algo-ori/evaluation/eval.py`.
