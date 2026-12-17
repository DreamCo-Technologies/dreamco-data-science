import unittest

from dreamco_data_science.profile import (
    BuddyEnvelope,
    profile_rows,
    sign_envelope,
    validate_required_columns,
    verify_envelope,
)


class DataScienceTests(unittest.TestCase):
    def test_profile_reports_missingness_duplicates_and_numeric_range(self):
        rows = [
            {"age": 20, "city": "A"},
            {"age": None, "city": "B"},
            {"age": 20, "city": "A"},
        ]
        profile = profile_rows(rows)
        self.assertEqual(profile.row_count, 3)
        self.assertEqual(profile.duplicate_rows, 1)
        self.assertEqual(profile.columns["age"]["missing_count"], 1)
        self.assertEqual(profile.columns["age"]["numeric_max"], 20.0)

    def test_required_columns(self):
        self.assertEqual(validate_required_columns([{"x": 1}], {"x", "y"}), ["y"])

    def test_empty_dataset_is_well_defined(self):
        profile = profile_rows([])
        self.assertEqual(profile.row_count, 0)
        self.assertEqual(profile.column_count, 0)

    def test_buddy_envelope_signature(self):
        envelope = BuddyEnvelope(
            "t", "DreamCo-Technologies/dreamco-data-science",
            "profile", "2026-12-03T00:00:00Z", {},
        )
        signed = sign_envelope(envelope, b"l" * 32)
        self.assertTrue(verify_envelope(
            signed, b"l" * 32, "DreamCo-Technologies/dreamco-data-science"
        ))
        with self.assertRaises(ValueError):
            sign_envelope(envelope, b"short")
        self.assertFalse(verify_envelope(signed, b"short", "DreamCo-Technologies/dreamco-data-science"))

    def test_required_field_completeness_is_reported(self):
        profile = profile_rows(
            [{"id": "1", "value": 10}, {"id": "2", "value": None}, {"id": "3"}],
            required_fields=["id", "value"],
        )
        self.assertEqual(profile.missing_required_fields, [])
        self.assertEqual(profile.rows_missing_required_fields, 2)

    def test_missing_required_column_is_reported(self):
        profile = profile_rows([{"id": "1"}], required_fields=["id", "amount"])
        self.assertEqual(profile.missing_required_fields, ["amount"])
        self.assertEqual(profile.rows_missing_required_fields, 1)

    def test_sensitive_columns_suppress_distinct_and_numeric_summaries(self):
        rows = [
            {"id": "1", "salary": 100000, "customer_email": "one@example.test"},
            {"id": "2", "salary": 120000, "customer_email": "two@example.test"},
        ]
        profile = profile_rows(rows)
        self.assertTrue(profile.columns["salary"]["sensitive"])
        self.assertTrue(profile.columns["customer_email"]["sensitive"])
        self.assertNotIn("numeric_min", profile.columns["salary"])
        self.assertNotIn("distinct_count", profile.columns["customer_email"])

    def test_profile_rejects_nested_nonfinite_and_unbounded_rows(self):
        for rows in ([{"payload": {"nested": True}}], [{"value": float("nan")}]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                profile_rows(rows)
        with self.assertRaises(ValueError):
            profile_rows({"id": str(index)} for index in range(100_001))
        with self.assertRaises(ValueError):
            profile_rows({"payload": "x" * 8_000} for _ in range(1_100))
        with self.assertRaises(ValueError):
            profile_rows([], required_fields=(f"field-{index}" for index in range(501)))
        with self.assertRaises(ValueError):
            profile_rows([{"huge_integer": 1 << 5000}])


if __name__ == "__main__":
    unittest.main()
