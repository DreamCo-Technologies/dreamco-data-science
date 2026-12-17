import unittest
import dreamco_data_science.analytics as analytics
from dreamco_data_science.analytics import (
    pearson_correlation,
    quantile,
    summarize,
    validate_numeric,
    validate_split_integrity,
)


class AnalyticsTests(unittest.TestCase):
    def test_summary_and_quantiles(self):
        result = summarize([1, 2, 3, 4])
        self.assertEqual(result["count"], 4)
        self.assertEqual(result["mean"], 2.5)
        self.assertEqual(result["median"], 2.5)
        self.assertEqual(quantile([1, 2, 3, 4], 0.25), 1.75)

    def test_rejects_empty_nan_boolean_and_strings(self):
        for values in ([], [float("nan")], [True, False], ["1", "2"]):
            with self.subTest(values=values), self.assertRaises(ValueError):
                validate_numeric(values)

    def test_correlation_and_constant_guard(self):
        self.assertAlmostEqual(pearson_correlation([1, 2, 3], [2, 4, 6]), 1.0)
        with self.assertRaises(ValueError):
            pearson_correlation([1, 1], [2, 3])

    def test_iterable_consumption_is_bounded(self):
        original = analytics.MAX_OBSERVATIONS
        analytics.MAX_OBSERVATIONS = 5
        try:
            with self.assertRaises(ValueError):
                validate_numeric(iter(range(6)))
            with self.assertRaises(ValueError):
                validate_split_integrity(iter(["a", "b", "c"]), ["d"], ["e", "f"])
        finally:
            analytics.MAX_OBSERVATIONS = original

    def test_split_integrity(self):
        counts = validate_split_integrity(["a", "b"], ["c"], ["d"])
        self.assertEqual(counts, {"train": 2, "validation": 1, "test": 1})
        with self.assertRaises(ValueError):
            validate_split_integrity(["a"], ["a"], ["b"])
        with self.assertRaises(ValueError):
            validate_split_integrity(["a"], [], ["b"])


if __name__ == "__main__":
    unittest.main()
