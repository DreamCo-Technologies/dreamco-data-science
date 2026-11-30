import unittest
from dreamco_data_science.quality import profile_rows
class QualityTests(unittest.TestCase):
    def test_missing_and_duplicate_profile(self):
        rows=[{"id":"1","value":"2"},{"id":"2","value":""},{"id":"1","value":"2"}]
        result=profile_rows(rows,required_fields=("id","value"))
        self.assertEqual(result["rows"],3)
        self.assertEqual(result["missing_by_column"]["value"],1)
        self.assertEqual(result["rows_missing_required_fields"],1)
        self.assertEqual(result["duplicate_rows"],1)
    def test_empty_dataset_rejected(self):
        with self.assertRaises(ValueError): profile_rows([])
if __name__=="__main__": unittest.main()
