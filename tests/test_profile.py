import unittest
from dreamco_data_science.profile import profile_rows,validate_required_columns,BuddyEnvelope,sign_envelope,verify_envelope
class DataScienceTests(unittest.TestCase):
    def test_profile_reports_missingness_duplicates_and_numeric_range(self):
        rows=[{"age":20,"city":"A"},{"age":None,"city":"B"},{"age":20,"city":"A"}]
        p=profile_rows(rows);self.assertEqual(p.row_count,3);self.assertEqual(p.duplicate_rows,1)
        self.assertEqual(p.columns["age"]["missing_count"],1);self.assertEqual(p.columns["age"]["numeric_max"],20.0)
    def test_required_columns(self):
        self.assertEqual(validate_required_columns([{"x":1}],{"x","y"}),["y"])
    def test_empty_dataset_is_well_defined(self):
        p=profile_rows([]);self.assertEqual(p.row_count,0);self.assertEqual(p.column_count,0)
    def test_buddy_envelope_signature(self):
        e=BuddyEnvelope("t","DreamCo-Technologies/dreamco-data-science","profile","2026-12-03T00:00:00Z",{})
        s=sign_envelope(e,b"key");self.assertTrue(verify_envelope(s,b"key","DreamCo-Technologies/dreamco-data-science"))
if __name__=="__main__":unittest.main()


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
            profile_rows(({"id": str(index)} for index in range(100_001)))
