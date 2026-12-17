import json
from pathlib import Path
import unittest

from dreamco_data_science.adapter import OPERATIONS, TASK_FIELDS, TASK_SCHEMA, RESULT_SCHEMA


ROOT = Path(__file__).resolve().parents[1]


class ContractConsistencyTests(unittest.TestCase):
    def test_task_and_result_schemas_match_adapter_contract(self):
        task = json.loads((ROOT / "contracts/specialist-task.v1.schema.json").read_text(encoding="utf-8"))
        result = json.loads((ROOT / "contracts/specialist-result.v1.schema.json").read_text(encoding="utf-8"))
        self.assertEqual(task["properties"]["schema"]["const"], TASK_SCHEMA)
        self.assertEqual(set(task["required"]), TASK_FIELDS)
        self.assertFalse(task["additionalProperties"])
        self.assertEqual(set(task["properties"]["operation"]["enum"]), OPERATIONS)
        self.assertEqual(result["properties"]["schema"]["const"], RESULT_SCHEMA)
        self.assertFalse(result["additionalProperties"])
        self.assertEqual(set(result["properties"]["operation"]["enum"]), OPERATIONS)
        self.assertIn("result_key_id", result["required"])

    def test_capability_manifest_matches_supported_operations(self):
        manifest = json.loads((ROOT / ".dreamco/capability.json").read_text(encoding="utf-8"))
        self.assertEqual(set(manifest["integration"]["supported_operations"]), OPERATIONS)
        self.assertTrue(manifest["integration"]["adapter_available"])
        self.assertFalse(manifest["verification"]["runtime_verified"])
        self.assertEqual(
            manifest["verification"]["last_verified_commit"],
            "9d2dc522e0412bfa69b061b5bcc4258968b05676",
        )


if __name__ == "__main__":
    unittest.main()
