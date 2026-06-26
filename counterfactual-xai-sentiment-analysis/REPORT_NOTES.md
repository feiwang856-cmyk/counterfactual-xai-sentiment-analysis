# Notes on the Original Report

The paper is preserved unchanged in `report/research_and_development_paper.pdf`.

## Important correction

The abstract says:

> LIME slightly outperforms LIME ...

Based on the Results section, the intended comparison is:

> LIME slightly outperforms the occlusion method in detecting modified sentiment words.

## Method naming

The paper labels the token-masking probability-difference method as SHAP. The
described computation is feature occlusion rather than standard SHAP. The repository
uses precise terminology while keeping the original report unchanged.

## Metric naming

The reported "semantic overlap" is implemented in the paper as Jaccard similarity
between top-feature sets. This repository calls it normalized top-feature overlap,
because it does not use embeddings or another semantic similarity model.
