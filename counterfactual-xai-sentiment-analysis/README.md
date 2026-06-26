# Counterfactual XAI for Sentiment Analysis

A Research and Development course project examining the stability of local explanation
methods under counterfactual sentiment changes.

The study compares:

- **LIME**, using a locally weighted surrogate model;
- a **mask-occlusion attribution method**, described as SHAP in the original report;
- a fine-tuned **XLM-RoBERTa** three-class sentiment classifier;
- 47 manually constructed counterfactual text pairs.

## Reported findings

| Metric | Reported result |
|---|---:|
| Validation accuracy | 83.3% |
| Counterfactual sentiment flip rate | 92.6% |
| LIME modified-word detection | 74.1% |
| Occlusion modified-word detection | 66.7% |
| Agreement between methods | 54.3% |
| LIME internal feature overlap | 0.243 |
| Occlusion internal feature overlap | 0.230 |
| Cross-method overlap on original texts | 0.589 |
| Occlusion runtime per pair | 0.57 s |
| LIME runtime per pair | 7.54 s |

![Reported explanation rates](results/figures/reported_explanation_rates.png)

## Important terminology note

The original paper calls the custom masking method **SHAP**. Its implementation is
described as replacing one token at a time with the model's mask token and measuring
the probability difference. That is a useful occlusion attribution method, but it is
not the standard SHAP algorithm or the `shap` Python package.

For technical accuracy, this repository calls it:

> **mask occlusion (SHAP-style in the original report)**

The paper PDF is preserved unchanged in `report/`.

## Reproducibility status

This repository was reconstructed from:

- the final seven-page paper;
- `train.csv` with 27,481 rows;
- `test.csv` with 3,534 rows.

The following original artifacts were not supplied:

- the fine-tuned model checkpoint;
- the original training and explanation code;
- the 47 counterfactual text pairs;
- pair-level explanation outputs.

Therefore, the numerical findings above are preserved as **reported results**, not
independently reproduced results. The repository provides a clean reimplementation of
the workflow so the experiment can be rerun once the original pairs or equivalent new
pairs are supplied.

## Repository structure

```text
counterfactual-xai-sentiment-analysis/
├── README.md
├── PROJECT_NOTES.md
├── REPRODUCIBILITY.md
├── DATA.md
├── REPORT_NOTES.md
├── GITHUB_SETUP.md
├── config/
├── data/
│   ├── examples/
│   └── raw/                 # ignored by Git
├── notebooks/
├── report/
├── results/
├── src/
├── tests/
└── .github/workflows/
```

## Dataset profile

The available local files contain:

| Split | Rows | Negative | Neutral | Positive |
|---|---:|---:|---:|---:|
| Train | 27,481 | 7,781 | 11,118 | 8,582 |
| Test | 3,534 | 1,001 | 1,430 | 1,103 |

Raw competition files are intentionally excluded from this public-ready archive.
See `DATA.md`.

## Installation

Python 3.10 or newer is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

A CUDA-capable GPU is strongly recommended for fine-tuning XLM-RoBERTa and
generating hundreds of LIME perturbations per text.

## 1. Add the data locally

After accepting the Kaggle competition rules, place the files here:

```text
data/raw/train.csv
data/raw/test.csv
```

For the counterfactual experiment, create:

```text
data/raw/counterfactual_pairs.csv
```

Use the schema demonstrated in:

```text
data/examples/counterfactual_pairs_example.csv
```

## 2. Fine-tune the classifier

```bash
python src/train_classifier.py \
  --train-csv data/raw/train.csv \
  --output-dir artifacts/xlmr_sentiment
```

## 3. Generate LIME and occlusion explanations

```bash
python src/run_counterfactual_analysis.py \
  --model-dir artifacts/xlmr_sentiment \
  --pairs-csv data/raw/counterfactual_pairs.csv \
  --output-csv artifacts/counterfactual_results.csv
```

## 4. Summarize the results

```bash
python src/summarize_results.py \
  artifacts/counterfactual_results.csv \
  --output-json artifacts/summary.json
```

## 5. Run tests

```bash
python -m unittest discover -s tests
```

## Main research questions

1. Do explanation methods identify the sentiment-bearing words changed in a
   counterfactual pair?
2. Do their top-ranked features remain stable after a minimal sentiment edit?
3. How much do LIME and the occlusion method agree?
4. What is the computational trade-off between the two methods?

## Ethical considerations

The dataset contains public social-media text and may reflect demographic,
linguistic, and platform-specific biases. Local explanations are approximations of
model behavior and should not be treated as causal accounts of model reasoning.

## Authorship

The supplied PDF uses anonymous ACL submission formatting. Before publishing this
repository, add every project contributor to `AUTHORS.md`.
