# Data

## Source

The project uses files from the Kaggle competition **Tweet Sentiment Extraction**:

- `train.csv`
- `test.csv`

The local files supplied for reconstruction have the following schemas:

```text
train.csv: textID, text, selected_text, sentiment
test.csv:  textID, text, sentiment
```

## Public repository policy

The raw competition files are not included in this archive. Access to the Kaggle data
requires signing in and accepting the competition rules, and the competition rules
restrict sharing data outside the permitted competition context.

Download the data through Kaggle and place it locally under:

```text
data/raw/train.csv
data/raw/test.csv
```

These paths are ignored by Git.

## Counterfactual pairs

The original 47 pairs were not recovered. A synthetic schema example is provided at:

```text
data/examples/counterfactual_pairs_example.csv
```

Required columns:

```text
pair_id
original_text
counterfactual_text
modified_original
modified_counterfactual
```

Do not present the example rows as the original experimental dataset.
