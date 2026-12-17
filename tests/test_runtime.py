import json
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from dreamco_data_science.adapter import (
    CAPABILITY_ID,
    REPOSITORY,
    RESULT_SCHEMA,
    TASK_SCHEMA,
    sign_task,
    verify_result_signature,
)
from dreamco_data_science.runtime import AdapterRuntime, SQLiteNonceStore, create_adapter_router


TASK_KEY = b"data-science-task-key-material-32bytes"
RESULT_KEY = b"data-science-result-key-material-32bytes"
TASK_KEY_ID = "task-key-v1"
RESULT_KEY_ID = "result-key-v1"
SOURCE_COMMIT = "b" * 40


class SQLiteNonceStoreTests(unittest.TestCase):
    def test_nonce_is_durable_and_unique_across_store_instances(self):
        import tempfile

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "nonce.sqlite3"
            first = SQLiteNonceStore(path)
            self.assertTrue(first.consume("task-1", "nonce_0123456789ABCDEF"))
            second = SQLiteNonceStore(path)
            self.assertFalse(second.consume("task-1", "nonce_0123456789ABCDEF"))
            self.assertFalse(second.consume("task-1", "nonce_1123456789ABCDEF"))
            self.assertFalse(second.consume("task-2", "nonce_0123456789ABCDEF"))
            self.assertTrue(second.consume("task-2", "nonce_2123456789ABCDEF"))

    def test_nonce_store_rejects_malformed_identifiers(self):
        import tempfile

        with tempfile.TemporaryDirectory() as directory:
            store = SQLiteNonceStore(Path(directory) / "nonce.sqlite3")
            with self.assertRaises(ValueError):
                store.consume("", "nonce_0123456789ABCDEF")
            with self.assertRaises(ValueError):
                store.consume("task-1", "short")


class AdapterRouterTests(unittest.TestCase):
    def make_task(self, *, task_id="task-router-1", nonce="nonce_0123456789ABCDEF"):
        now = datetime.now(timezone.utc)
        unsigned = {
            "schema": TASK_SCHEMA,
            "task_id": task_id,
            "capability_id": CAPABILITY_ID,
            "target_repository": REPOSITORY,
            "target_commit": SOURCE_COMMIT,
            "operation": "numeric_summary",
            "objective": "Summarize a bounded synthetic numeric sample.",
            "issued_at": now.isoformat(),
            "expires_at": (now + timedelta(minutes=2)).isoformat(),
            "nonce": nonce,
            "key_id": TASK_KEY_ID,
            "inputs": {"values": [1, 2, 3]},
            "approval": {"grant_id": "grant-1", "scope": "dreamco.data_science"},
        }
        return sign_task(unsigned, TASK_KEY)

    def build_client(self, *, approved=True):
        import tempfile

        self.tempdir = tempfile.TemporaryDirectory()
        self.addCleanup(self.tempdir.cleanup)
        nonce_store = SQLiteNonceStore(Path(self.tempdir.name) / "nonce.sqlite3")
        principal = {"value": SimpleNamespace(tenant_id="tenant-a", user_id="user-a")}
        runtime = AdapterRuntime(
            task_verification_key=TASK_KEY,
            expected_key_id=TASK_KEY_ID,
            result_signing_key=RESULT_KEY,
            result_key_id=RESULT_KEY_ID,
            expected_commit=SOURCE_COMMIT,
            approval_verifier=lambda user, approval, context: (
                approved and user.tenant_id == "tenant-a"
                and user.user_id == "user-a" and approval.get("grant_id") == "grant-1"
            ),
            consume_nonce=nonce_store.consume,
        )
        app = FastAPI()
        app.include_router(create_adapter_router(
            principal_dependency=lambda: principal["value"],
            runtime_dependency=lambda: runtime,
        ))
        return TestClient(app), principal

    def test_authenticated_http_adapter_executes_and_signs_result(self):
        client, _ = self.build_client()
        response = client.post("/internal/v1/data-science/execute", json=self.make_task())
        self.assertEqual(response.status_code, 200)
        result = response.json()
        self.assertEqual(result["schema"], RESULT_SCHEMA)
        self.assertEqual(result["source_commit"], SOURCE_COMMIT)
        self.assertEqual(result["result"]["mean"], 2.0)
        self.assertTrue(verify_result_signature(result, RESULT_KEY, RESULT_KEY_ID))

    def test_http_adapter_rejects_replay_and_failed_approval(self):
        client, _ = self.build_client()
        task = self.make_task()
        self.assertEqual(client.post("/internal/v1/data-science/execute", json=task).status_code, 200)
        replay = client.post("/internal/v1/data-science/execute", json=task)
        self.assertEqual(replay.status_code, 409)
        self.assertEqual(replay.json()["detail"]["code"], "REPLAY_DETECTED")

        denied, _ = self.build_client(approved=False)
        response = denied.post(
            "/internal/v1/data-science/execute",
            json=self.make_task(task_id="task-denied", nonce="nonce_1123456789ABCDEF"),
        )
        self.assertEqual(response.status_code, 403)
        self.assertEqual(response.json()["detail"]["code"], "APPROVAL_REQUIRED")

    def test_http_adapter_rejects_oversized_non_json_and_duplicate_key_requests(self):
        client, _ = self.build_client()
        url = "/internal/v1/data-science/execute"

        oversized = client.post(
            url,
            content=json.dumps({"key_id": TASK_KEY_ID, "padding": "x" * 33_000}),
            headers={"content-type": "application/json"},
        )
        self.assertEqual(oversized.status_code, 413)
        self.assertEqual(oversized.json()["detail"]["code"], "PAYLOAD_TOO_LARGE")

        non_json = client.post(url, content="{}", headers={"content-type": "text/plain"})
        self.assertEqual(non_json.status_code, 415)

        duplicate = client.post(
            url,
            content='{"key_id":"task-key-v1","key_id":"task-key-v1"}',
            headers={"content-type": "application/json"},
        )
        self.assertEqual(duplicate.status_code, 422)
        self.assertEqual(duplicate.json()["detail"]["code"], "INVALID_REQUEST")

        non_finite = client.post(
            url,
            content='{"key_id":"task-key-v1","value":NaN}',
            headers={"content-type": "application/json"},
        )
        self.assertEqual(non_finite.status_code, 422)
        self.assertEqual(non_finite.json()["detail"]["code"], "INVALID_REQUEST")

        deeply_nested = client.post(
            url,
            content='{"key_id":"task-key-v1","nested":' + ("[" * 2_000) + "0" + ("]" * 2_000) + "}",
            headers={"content-type": "application/json"},
        )
        self.assertEqual(deeply_nested.status_code, 422)
        self.assertEqual(deeply_nested.json()["detail"]["code"], "INVALID_REQUEST")

    def test_http_adapter_fails_closed_for_missing_principal_or_runtime(self):
        client, principal = self.build_client()
        principal["value"] = SimpleNamespace(tenant_id="", user_id="user-a")
        invalid_principal = client.post(
            "/internal/v1/data-science/execute",
            json=self.make_task(task_id="task-empty-tenant", nonce="nonce_3123456789ABCDEF"),
        )
        self.assertEqual(invalid_principal.status_code, 401)

        app = FastAPI()
        app.include_router(create_adapter_router(
            principal_dependency=lambda: SimpleNamespace(tenant_id="tenant-a", user_id="user-a"),
            runtime_dependency=lambda: None,
        ))
        unavailable = TestClient(app).post(
            "/internal/v1/data-science/execute",
            json=self.make_task(task_id="task-no-runtime", nonce="nonce_4123456789ABCDEF"),
        )
        self.assertEqual(unavailable.status_code, 503)
        self.assertEqual(unavailable.json()["detail"]["code"], "RUNTIME_UNAVAILABLE")

    def test_http_adapter_uses_authenticated_principal_and_rejects_anonymous(self):
        app = FastAPI()

        def reject_anonymous():
            raise HTTPException(status_code=401, detail="Authentication required")

        app.include_router(create_adapter_router(
            principal_dependency=reject_anonymous,
            runtime_dependency=lambda: None,
        ))
        response = TestClient(app).post(
            "/internal/v1/data-science/execute",
            json=self.make_task(),
        )
        self.assertEqual(response.status_code, 401)


if __name__ == "__main__":
    unittest.main()
