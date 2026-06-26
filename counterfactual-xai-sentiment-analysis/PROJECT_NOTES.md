# Project Notes

## Original project

The paper studies LIME and a custom token-masking attribution method on a
three-class XLM-RoBERTa sentiment model. It uses 47 original/counterfactual text
pairs to investigate feature detection, explanation stability, method agreement,
confidence change, and runtime.

## Materials recovered

- Final paper in ACL format
- Kaggle `train.csv`
- Kaggle `test.csv`

## Materials not recovered

- Original source code
- Fine-tuned checkpoint
- The 47 counterfactual pairs
- Pair-level explanation outputs
- Random seeds and full environment metadata beyond what is described in the paper

No missing results or counterfactual pairs were fabricated.

## Reconstruction strategy

The `src/` implementation follows the paper's described workflow:

- XLM-RoBERTa sequence classification
- LIME with 1,000 perturbations, `bow=False`, cosine distance, and seed 42
- token masking with probability-difference attribution
- top-feature overlap using normalized token-set Jaccard similarity
- sentiment-flip, confidence, detection, overlap, and runtime summaries

The reconstructed implementation may not reproduce the original numerical results
exactly because model versions, hardware, manual counterfactuals, and the original
checkpoint are unavailable.
