import json
import re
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

    def test_repository_dispatch_allowlist_matches_all_adapter_operations(self):
        workflow = (ROOT / ".github/workflows/buddy-repository-intake.yml").read_text(encoding="utf-8")
        match = re.search(r'if payload.get\("operation"\) not in \{([^}]+)\}:', workflow)
        self.assertIsNotNone(match, "intake workflow must declare an explicit operation allowlist")
        allowed = set(re.findall(r'"([a-z_]+)"', match.group(1)))
        self.assertEqual(allowed, OPERATIONS)

    def test_capability_manifest_matches_supported_operations(self):
        manifest = json.loads((ROOT / ".dreamco/capability.json").read_text(encoding="utf-8"))
        self.assertEqual(set(manifest["integration"]["supported_operations"]), OPERATIONS)
        self.assertTrue(manifest["integration"]["adapter_available"])
        self.assertTrue(manifest["integration"]["runtime_available"])
        self.assertFalse(manifest["verification"]["runtime_verified"])
        self.assertIn("dreamco_data_science.runtime.create_adapter_router", manifest["integration"]["entrypoints"])
        self.assertFalse(manifest["verification"]["runtime_verified"])
        self.assertEqual(
            manifest["verification"]["last_verified_commit"],
            "2f2d43b209982c6736797f8e3deac9be63842e6e",
        )


if __name__ == "__main__":
    unittest.main()
