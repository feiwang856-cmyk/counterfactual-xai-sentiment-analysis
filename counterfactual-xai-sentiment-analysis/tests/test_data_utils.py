import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.data_utils import LABEL2ID, load_sentiment_csv


class DataTests(unittest.TestCase):
    def test_load_sentiment_csv(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "sample.csv"
            pd.DataFrame(
                {
                    "textID": ["a", "b", "c"],
                    "text": ["bad", "okay", "great"],
                    "sentiment": ["negative", "neutral", "positive"],
                }
            ).to_csv(path, index=False)
            df = load_sentiment_csv(path)
            self.assertEqual(df["label"].tolist(), [0, 1, 2])
            self.assertEqual(set(LABEL2ID), {"negative", "neutral", "positive"})


if __name__ == "__main__":
    unittest.main()
