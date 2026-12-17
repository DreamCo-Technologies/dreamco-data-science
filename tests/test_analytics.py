import unittest
import dreamco_data_science.analytics as analytics
from dreamco_data_science.analytics import (
    pearson_correlation,
    quantile,
    summarize,
    validate_numeric,
    validate_split_integrity,
    welch_group_comparison,
    detect_iqr_outliers,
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

    def test_welch_group_comparison_reports_two_sided_p_value_without_causal_claim(self):
        result = welch_group_comparison([1, 2, 3, 4, 5], [2, 3, 4, 5, 6])
        self.assertAlmostEqual(result["difference_treatment_minus_control"], 1.0)
        self.assertAlmostEqual(result["t_statistic"], 1.0)
        self.assertAlmostEqual(result["two_sided_p_value"], 0.3465935, places=5)
        self.assertEqual(result["test"], "welch_two_sample_t")
        self.assertEqual(result["multiple_comparison_adjustment"], "none")
        self.assertFalse(result["randomization_verified"])
        self.assertFalse(result["causal_interpretation_supported"])

    def test_welch_zero_variance_does_not_fabricate_a_p_value(self):
        equal = welch_group_comparison([5, 5, 5], [5, 5, 5])
        shifted = welch_group_comparison([5, 5, 5], [7, 7, 7])
        for result in (equal, shifted):
            self.assertIsNone(result["t_statistic"])
            self.assertIsNone(result["degrees_freedom"])
            self.assertIsNone(result["two_sided_p_value"])
            self.assertEqual(result["inference_status"], "undefined_zero_variance")
            self.assertFalse(result["causal_interpretation_supported"])
        self.assertEqual(shifted["difference_treatment_minus_control"], 2.0)

    def test_iqr_anomaly_detection_returns_positions_not_raw_values(self):
        result = detect_iqr_outliers([1, 2, 3, 4, 100])
        self.assertEqual(result["outlier_count"], 1)
        self.assertEqual(result["outlier_indices"], [4])
        self.assertNotIn("outlier_values", result)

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
