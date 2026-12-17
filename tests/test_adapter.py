import unittest
from datetime import datetime, timedelta, timezone

from dreamco_data_science.adapter import (
    CAPABILITY_ID,
    REPOSITORY,
    RESULT_SCHEMA,
    TASK_SCHEMA,
    TaskValidationError,
    execute_task,
    sign_task,
    verify_result_signature,
)


KEY = b"dreamco-test-key-material-32-bytes!"
KEY_ID = "dreamco-task-ci-2026-01"
RESULT_KEY = b"dreamco-result-key-material-32-bytes!!"
RESULT_KEY_ID = "dreamco-result-ci-2026-01"
COMMIT = "a" * 40
NOW = datetime(2026, 12, 17, 12, 0, tzinfo=timezone.utc)


def make_task(operation, inputs, **overrides):
    task = {
        "schema": TASK_SCHEMA,
        "task_id": "ds.task.0001",
        "capability_id": CAPABILITY_ID,
        "target_repository": REPOSITORY,
        "target_commit": COMMIT,
        "operation": operation,
        "objective": "Run a bounded offline data-science operation.",
        "issued_at": NOW.isoformat(),
        "expires_at": (NOW + timedelta(minutes=3)).isoformat(),
        "nonce": "nonce_0123456789ABCDEF",
        "key_id": KEY_ID,
        "inputs": inputs,
        "approval": {"grant_id": "grant-001", "scope": "dreamco.data_science"},
    }
    task.update(overrides)
    return sign_task(task, KEY)


class BuddyAdapterTests(unittest.TestCase):
    def setUp(self):
        self.consumed = set()

    def approval_ok(self, approval, task):
        return approval.get("grant_id") == "grant-001" and task["capability_id"] == CAPABILITY_ID

    def consume_once(self, task_id, nonce):
        pair = (task_id, nonce)
        if pair in self.consumed:
            return False
        self.consumed.add(pair)
        return True

    def execute(self, task, **overrides):
        args = {
            "task_verification_key": KEY,
            "result_signing_key": RESULT_KEY,
            "expected_key_id": KEY_ID,
            "result_key_id": RESULT_KEY_ID,
            "expected_commit": COMMIT,
            "approval_verifier": self.approval_ok,
            "consume_nonce": self.consume_once,
            "now": NOW,
        }
        args.update(overrides)
        return execute_task(task, **args)

    def test_dataset_profile_returns_signed_redacted_aggregate(self):
        task = make_task("dataset_profile", {
            "rows": [
                {"id": "1", "amount": 10.0, "email": "alice@example.test"},
                {"id": "2", "amount": 20.0, "email": "bob@example.test"},
            ],
            "required_fields": ["id", "amount"],
        })
        result = self.execute(task)
        self.assertEqual(result["schema"], RESULT_SCHEMA)
        self.assertEqual(result["status"], "success")
        self.assertEqual(result["source_commit"], COMMIT)
        self.assertEqual(result["result"]["row_count"], 2)
        self.assertTrue(result["result"]["columns"]["email"]["sensitive"])
        self.assertNotIn("distinct_count", result["result"]["columns"]["email"])
        self.assertNotIn("alice@example.test", str(result))
        self.assertTrue(verify_result_signature(result, RESULT_KEY, RESULT_KEY_ID))
        self.assertFalse(verify_result_signature(result, KEY, RESULT_KEY_ID))
        self.assertFalse(verify_result_signature(result, RESULT_KEY, "wrong-result-key"))
        tampered = dict(result)
        tampered["status"] = "failed"
        self.assertFalse(verify_result_signature(tampered, RESULT_KEY, RESULT_KEY_ID))

    def test_numeric_summary_correlation_and_split_integrity(self):
        summary = self.execute(make_task("numeric_summary", {"values": [1, 2, 3, 4]}))
        self.assertEqual(summary["result"]["mean"], 2.5)
        corr = self.execute(make_task(
            "pearson_correlation", {"left": [1, 2, 3], "right": [2, 4, 6]},
            task_id="ds.task.0002", nonce="nonce_1123456789ABCDEF",
        ))
        self.assertAlmostEqual(corr["result"]["pearson_r"], 1.0)
        splits = self.execute(make_task(
            "split_integrity",
            {"train_ids": ["a", "b"], "validation_ids": ["c"], "test_ids": ["d"]},
            task_id="ds.task.0003", nonce="nonce_2123456789ABCDEF",
        ))
        self.assertEqual(splits["result"], {"train": 2, "validation": 1, "test": 1})

    def test_welch_and_iqr_operations_are_allowlisted(self):
        comparison = self.execute(make_task(
            "welch_group_comparison",
            {"control": [1, 2, 3, 4, 5], "treatment": [2, 3, 4, 5, 6]},
            task_id="ds.task.0004", nonce="nonce_3123456789ABCDEF",
        ))
        self.assertAlmostEqual(comparison["result"]["two_sided_p_value"], 0.3465935, places=5)
        self.assertFalse(comparison["result"]["causal_interpretation_supported"])
        anomalies = self.execute(make_task(
            "iqr_outliers", {"values": [1, 2, 3, 4, 100]},
            task_id="ds.task.0005", nonce="nonce_4123456789ABCDEF",
        ))
        self.assertEqual(anomalies["result"]["outlier_indices"], [4])

    def test_invalid_signature_and_stale_commit_are_rejected(self):
        task = make_task("numeric_summary", {"values": [1, 2]})
        task["objective"] = "tampered after signing"
        with self.assertRaises(TaskValidationError) as caught:
            self.execute(task)
        self.assertEqual(caught.exception.code, "INVALID_SIGNATURE")

        task = make_task("numeric_summary", {"values": [1, 2]}, task_id="ds.task.0002",
                         nonce="nonce_1123456789ABCDEF", target_commit="b" * 40)
        with self.assertRaises(TaskValidationError) as caught:
            self.execute(task)
        self.assertEqual(caught.exception.code, "STALE_COMMIT")

    def test_approval_callback_receives_metadata_without_raw_inputs(self):
        task = make_task("numeric_summary", {"values": [1, 2]})
        def metadata_only_approval(approval, context):
            self.assertNotIn("inputs", context)
            self.assertIn("input_sha256", context)
            self.assertEqual(context["operation"], "numeric_summary")
            context["task_id"] = "tampered"
            approval["grant_id"] = "tampered"
            return True
        result = self.execute(task, approval_verifier=metadata_only_approval)
        self.assertEqual(result["result"]["mean"], 1.5)

    def test_approval_and_replay_protection_fail_closed(self):
        task = make_task("numeric_summary", {"values": [1, 2]})
        with self.assertRaises(TaskValidationError) as caught:
            self.execute(task, approval_verifier=lambda approval, payload: False)
        self.assertEqual(caught.exception.code, "APPROVAL_REQUIRED")
        self.assertEqual(self.consumed, set())

        self.execute(task)
        with self.assertRaises(TaskValidationError) as caught:
            self.execute(task)
        self.assertEqual(caught.exception.code, "REPLAY_DETECTED")

    def test_expired_and_oversized_tasks_are_rejected(self):
        task = make_task(
            "numeric_summary", {"values": [1, 2]},
            expires_at=(NOW - timedelta(seconds=1)).isoformat(),
        )
        with self.assertRaises(TaskValidationError) as caught:
            self.execute(task)
        self.assertEqual(caught.exception.code, "TASK_EXPIRED")

        long_lived = make_task(
            "numeric_summary", {"values": [1, 2]}, task_id="ds.task.long",
            nonce="nonce_5123456789ABCDEF", expires_at=(NOW + timedelta(minutes=6)).isoformat(),
        )
        with self.assertRaises(TaskValidationError) as caught:
            self.execute(long_lived)
        self.assertEqual(caught.exception.code, "TASK_EXPIRED")

        huge = make_task("dataset_profile", {
            "rows": [{"description": "x" * 40_000}],
        }, task_id="ds.task.0002", nonce="nonce_1123456789ABCDEF")
        with self.assertRaises(TaskValidationError) as caught:
            self.execute(huge)
        self.assertEqual(caught.exception.code, "PAYLOAD_TOO_LARGE")

    def test_host_approval_and_replay_store_errors_fail_closed(self):
        task = make_task("numeric_summary", {"values": [1, 2]})
        def approval_error(approval, context):
            raise RuntimeError("do not expose host error details")
        with self.assertRaises(TaskValidationError) as caught:
            self.execute(task, approval_verifier=approval_error)
        self.assertEqual(caught.exception.code, "APPROVAL_CHECK_FAILED")
        self.assertEqual(self.consumed, set())

        task = make_task("numeric_summary", {"values": [1, 2]}, task_id="ds.task.0006", nonce="nonce_6123456789ABCDEF")
        def replay_error(task_id, nonce):
            raise RuntimeError("replay store unavailable")
        with self.assertRaises(TaskValidationError) as caught:
            self.execute(task, consume_nonce=replay_error)
        self.assertEqual(caught.exception.code, "REPLAY_STORE_UNAVAILABLE")

    def test_unknown_operation_and_missing_host_services_are_rejected(self):
        task = make_task("run_shell", {})
        with self.assertRaises(TaskValidationError) as caught:
            self.execute(task)
        self.assertEqual(caught.exception.code, "CAPABILITY_UNAVAILABLE")

        task = make_task("numeric_summary", {"values": [1, 2]},
                         task_id="ds.task.0002", nonce="nonce_1123456789ABCDEF")
        with self.assertRaises(TaskValidationError) as caught:
            execute_task(
                task, task_verification_key=KEY, result_signing_key=RESULT_KEY,
                expected_key_id=KEY_ID, result_key_id=RESULT_KEY_ID,
                expected_commit=COMMIT, approval_verifier=None,
                consume_nonce=self.consume_once, now=NOW,
            )
        self.assertEqual(caught.exception.code, "HOST_POLICY_UNAVAILABLE")


if __name__ == "__main__":
    unittest.main()
