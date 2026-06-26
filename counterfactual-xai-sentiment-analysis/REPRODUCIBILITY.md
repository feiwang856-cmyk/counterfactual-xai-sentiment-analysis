# Reproducibility

## What is reproducible now

- Dataset schema and aggregate label distribution
- Data loading and stratified splitting
- XLM-RoBERTa fine-tuning pipeline
- LIME explanation pipeline
- Mask-occlusion attribution pipeline
- Counterfactual evaluation metrics
- Unit tests for token normalization, overlap, and data validation

## What remains report-only

The values in `results/reported_metrics.csv` come from the paper and have not been
independently reproduced because the original model checkpoint and 47 counterfactual
pairs were not available.

## Expected sources of variation

- stochastic model fine-tuning;
- different versions of PyTorch and Transformers;
- different GPU hardware;
- LIME perturbation sampling;
- manual counterfactual wording;
- tokenizer and library updates;
- the distinction between standard SHAP and the custom occlusion method.

## Recommended reproduction protocol

1. Freeze package versions and record the GPU model.
2. Preserve the train/validation split indices.
3. Store the fine-tuned checkpoint and tokenizer.
4. Version the counterfactual-pair CSV.
5. Save every pair-level explanation and runtime.
6. Repeat LIME with several random seeds.
7. Report confidence intervals or distributions, not only means.
