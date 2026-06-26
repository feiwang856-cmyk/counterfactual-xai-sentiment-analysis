import unittest

from src.metrics import jaccard_overlap, modified_term_detected, normalize_token


class MetricTests(unittest.TestCase):
    def test_sentencepiece_normalization(self):
        self.assertEqual(normalize_token("▁Wonderful"), "wonderful")

    def test_jaccard_overlap(self):
        score = jaccard_overlap(["▁great", "movie"], ["great", "film"])
        self.assertAlmostEqual(score, 1 / 3)

    def test_modified_term_detection(self):
        self.assertTrue(
            modified_term_detected(["▁hate", "movie"], "love", "hate")
        )
        self.assertFalse(
            modified_term_detected(["movie", "plot"], "love", "hate")
        )


if __name__ == "__main__":
    unittest.main()
