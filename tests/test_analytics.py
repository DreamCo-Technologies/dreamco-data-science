import unittest
from dreamco_data_science.analytics import summarize,validate_numeric
class AnalyticsTests(unittest.TestCase):
 def test_summary(self):
  result=summarize([1,2,3]);self.assertEqual(result["mean"],2);self.assertEqual(result["median"],2)
 def test_empty_rejected(self):
  with self.assertRaises(ValueError):validate_numeric([])
 def test_nan_rejected(self):
  with self.assertRaises(ValueError):validate_numeric([1,float("nan")])
if __name__=="__main__":unittest.main()
