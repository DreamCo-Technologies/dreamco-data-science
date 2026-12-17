"""Authenticated, bounded, read-only Buddy task adapter for DreamCo data science.

The host supplies separate task-verification and result-signing keys, a trusted
approval verifier and an atomic persistent nonce consumer. This module never accesses the network, filesystem, credentials store,
or external data systems.
"""
from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timedelta, timezone
import hashlib
import hmac
import json
import re
from typing import Any, Callable

from .analytics import (
    detect_iqr_outliers, pearson_correlation, summarize,
    validate_split_integrity, welch_group_comparison,
)
from .profile import profile_rows

TASK_SCHEMA = "dreamco.specialist_task.v1"
RESULT_SCHEMA = "dreamco.specialist_result.v1"
REPOSITORY = "DreamCo-Technologies/dreamco-data-science"
CAPABILITY_ID = "dreamco.data_science"
MAX_TASK_BYTES = 32 * 1024
MAX_OBJECTIVE_CHARS = 8_000
MAX_PROFILE_TASK_ROWS = 1_000
MAX_NUMERIC_TASK_VALUES = 10_000
MAX_SPLIT_IDS = 100_000
MAX_TASK_LIFETIME = timedelta(minutes=5)
TASK_FIELDS = {
    "schema", "task_id", "capability_id", "target_repository", "target_commit",
    "operation", "objective", "issued_at", "expires_at", "nonce", "key_id",
    "inputs", "approval", "signature",
}
OPERATIONS = {"dataset_profile", "numeric_summary", "pearson_correlation", "split_integrity", "welch_group_comparison", "iqr_outliers"}
TASK_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,127}\Z")
NONCE_RE = re.compile(r"[A-Za-z0-9_-]{16,128}\Z")
KEY_ID_RE = re.compile(r"[A-Za-z0-9._-]{1,64}\Z")
SHA_RE = re.compile(r"[0-9a-f]{40}\Z")
HEX_SIGNATURE_RE = re.compile(r"[0-9a-f]{64}\Z")


class TaskValidationError(ValueError):
    """Safe, non-sensitive task rejection with a stable machine-readable code."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def _fail(code: str, message: str) -> None:
    raise TaskValidationError(code, message)


def _json_bytes(value: Any) -> bytes:
    try:
        return json.dumps(
            value, sort_keys=True, separators=(",", ":"),
            ensure_ascii=False, allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError, RecursionError) as exc:
        raise TaskValidationError("INVALID_REQUEST", "Task must contain finite JSON-compatible values.") from exc


def _require_key(key: bytes) -> None:
    if not isinstance(key, bytes) or len(key) < 32:
        _fail("KEY_UNAVAILABLE", "A host-managed HMAC key of at least 32 bytes is required.")


def _unsigned_task(task: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in task.items() if key != "signature"}


def sign_task(task: dict[str, Any], signing_key: bytes) -> dict[str, Any]:
    """Sign a task before dispatch; key material remains with the caller."""
    _require_key(signing_key)
    if not isinstance(task, dict):
        _fail("INVALID_REQUEST", "Task must be a JSON object.")
    unsigned = _unsigned_task(task)
    signature = hmac.new(signing_key, _json_bytes(unsigned), hashlib.sha256).hexdigest()
    return {**unsigned, "signature": signature}


def verify_task_signature(task: dict[str, Any], signing_key: bytes) -> bool:
    try:
        _require_key(signing_key)
        signature = task.get("signature")
        if not isinstance(signature, str) or not HEX_SIGNATURE_RE.fullmatch(signature):
            return False
        expected = hmac.new(signing_key, _json_bytes(_unsigned_task(task)), hashlib.sha256).hexdigest()
        return hmac.compare_digest(expected, signature)
    except (TaskValidationError, AttributeError):
        return False


def verify_result_signature(
    result: dict[str, Any], signing_key: bytes, expected_key_id: str
) -> bool:
    try:
        _require_key(signing_key)
        if (result.get("schema") != RESULT_SCHEMA
                or result.get("capability_id") != CAPABILITY_ID
                or result.get("target_repository") != REPOSITORY
                or not isinstance(result.get("source_commit"), str)
                or not SHA_RE.fullmatch(result["source_commit"])
                or result.get("status") != "success"):
            return False
        if not isinstance(expected_key_id, str) or not KEY_ID_RE.fullmatch(expected_key_id):
            return False
        if result.get("result_key_id") != expected_key_id:
            return False
        signature = result.get("signature")
        if not isinstance(signature, str) or not HEX_SIGNATURE_RE.fullmatch(signature):
            return False
        unsigned = {key: value for key, value in result.items() if key != "signature"}
        expected = hmac.new(signing_key, _json_bytes(unsigned), hashlib.sha256).hexdigest()
        return hmac.compare_digest(expected, signature)
    except (TaskValidationError, AttributeError, KeyError):
        return False


def _timestamp(value: Any, field: str) -> datetime:
    if not isinstance(value, str):
        _fail("INVALID_REQUEST", f"{field} must be a timezone-aware ISO-8601 timestamp.")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise TaskValidationError("INVALID_REQUEST", f"{field} must be a timezone-aware ISO-8601 timestamp.") from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        _fail("INVALID_REQUEST", f"{field} must include a timezone.")
    return parsed.astimezone(timezone.utc)


def _validate_task_shape(task: Any) -> None:
    if not isinstance(task, dict) or set(task) != TASK_FIELDS:
        _fail("INVALID_REQUEST", "Task fields do not match the specialist task contract.")
    if task["schema"] != TASK_SCHEMA:
        _fail("INVALID_REQUEST", "Unsupported specialist task schema.")
    if task["capability_id"] != CAPABILITY_ID:
        _fail("CAPABILITY_UNAVAILABLE", "Task targets an unsupported capability.")
    if task["target_repository"] != REPOSITORY:
        _fail("WRONG_TARGET", "Task target repository does not match this specialist.")
    if not isinstance(task["task_id"], str) or not TASK_ID_RE.fullmatch(task["task_id"]):
        _fail("INVALID_REQUEST", "Task identifier is invalid.")
    if not isinstance(task["target_commit"], str) or not SHA_RE.fullmatch(task["target_commit"]):
        _fail("INVALID_REQUEST", "Task must pin a full immutable target commit SHA.")
    if not isinstance(task["operation"], str) or task["operation"] not in OPERATIONS:
        _fail("CAPABILITY_UNAVAILABLE", "Requested operation is not supported.")
    if not isinstance(task["objective"], str) or not task["objective"].strip() or len(task["objective"]) > MAX_OBJECTIVE_CHARS:
        _fail("INVALID_REQUEST", "Task objective is empty or exceeds the contract limit.")
    if not isinstance(task["nonce"], str) or not NONCE_RE.fullmatch(task["nonce"]):
        _fail("INVALID_REQUEST", "Task nonce is invalid.")
    if not isinstance(task["key_id"], str) or not KEY_ID_RE.fullmatch(task["key_id"]):
        _fail("INVALID_REQUEST", "Task key identifier is invalid.")
    if not isinstance(task["inputs"], dict) or not isinstance(task["approval"], dict):
        _fail("INVALID_REQUEST", "Task inputs and approval must be JSON objects.")
    if not isinstance(task["signature"], str) or not HEX_SIGNATURE_RE.fullmatch(task["signature"]):
        _fail("INVALID_SIGNATURE", "Task signature is malformed.")
    if len(_json_bytes(task)) > MAX_TASK_BYTES:
        _fail("PAYLOAD_TOO_LARGE", "Task exceeds the 32 KiB dispatch limit.")


def _run_operation(operation: str, inputs: dict[str, Any]) -> dict[str, Any]:
    if operation == "dataset_profile":
        if set(inputs) - {"rows", "required_fields", "sensitive_fields"} or not isinstance(inputs.get("rows"), list):
            _fail("INVALID_REQUEST", "Dataset profile inputs do not match the operation contract.")
        if len(inputs["rows"]) > MAX_PROFILE_TASK_ROWS:
            _fail("PAYLOAD_TOO_LARGE", "Dataset profile exceeds the per-task row limit.")
        required = inputs.get("required_fields", [])
        sensitive = inputs.get("sensitive_fields", [])
        if not isinstance(required, list) or not isinstance(sensitive, list):
            _fail("INVALID_REQUEST", "Required and sensitive fields must be arrays.")
        try:
            return asdict(profile_rows(inputs["rows"], required, sensitive))
        except (TypeError, ValueError, OverflowError) as exc:
            raise TaskValidationError("INVALID_DATA", "Dataset rows failed validation.") from exc
    if operation == "numeric_summary":
        if set(inputs) != {"values"} or not isinstance(inputs["values"], list):
            _fail("INVALID_REQUEST", "Numeric summary inputs do not match the operation contract.")
        if len(inputs["values"]) > MAX_NUMERIC_TASK_VALUES:
            _fail("PAYLOAD_TOO_LARGE", "Numeric summary exceeds the observation limit.")
        try:
            return summarize(inputs["values"])
        except (TypeError, ValueError, OverflowError) as exc:
            raise TaskValidationError("INVALID_DATA", "Numeric observations failed validation.") from exc
    if operation == "pearson_correlation":
        if set(inputs) != {"left", "right"} or not isinstance(inputs["left"], list) or not isinstance(inputs["right"], list):
            _fail("INVALID_REQUEST", "Correlation inputs do not match the operation contract.")
        if max(len(inputs["left"]), len(inputs["right"])) > MAX_NUMERIC_TASK_VALUES:
            _fail("PAYLOAD_TOO_LARGE", "Correlation input exceeds the observation limit.")
        try:
            return {"pearson_r": pearson_correlation(inputs["left"], inputs["right"])}
        except (TypeError, ValueError, OverflowError) as exc:
            raise TaskValidationError("INVALID_DATA", "Correlation observations failed validation.") from exc
    if operation == "welch_group_comparison":
        if set(inputs) != {"control", "treatment"} or not isinstance(inputs["control"], list) or not isinstance(inputs["treatment"], list):
            _fail("INVALID_REQUEST", "Welch comparison inputs do not match the operation contract.")
        if max(len(inputs["control"]), len(inputs["treatment"])) > MAX_NUMERIC_TASK_VALUES:
            _fail("PAYLOAD_TOO_LARGE", "Welch comparison exceeds the observation limit.")
        try:
            return welch_group_comparison(inputs["control"], inputs["treatment"])
        except (TypeError, ValueError, OverflowError) as exc:
            raise TaskValidationError("INVALID_DATA", "Group comparison observations failed validation.") from exc
    if operation == "iqr_outliers":
        if set(inputs) - {"values", "multiplier"} or not isinstance(inputs.get("values"), list):
            _fail("INVALID_REQUEST", "IQR anomaly inputs do not match the operation contract.")
        if len(inputs["values"]) > MAX_NUMERIC_TASK_VALUES:
            _fail("PAYLOAD_TOO_LARGE", "IQR anomaly input exceeds the observation limit.")
        multiplier = inputs.get("multiplier", 1.5)
        try:
            return detect_iqr_outliers(inputs["values"], multiplier)
        except (TypeError, ValueError, OverflowError) as exc:
            raise TaskValidationError("INVALID_DATA", "IQR anomaly observations failed validation.") from exc
    if operation == "split_integrity":
        expected = {"train_ids", "validation_ids", "test_ids"}
        if set(inputs) != expected or any(not isinstance(inputs[key], list) for key in expected):
            _fail("INVALID_REQUEST", "Split-integrity inputs do not match the operation contract.")
        if sum(len(inputs[key]) for key in expected) > MAX_SPLIT_IDS:
            _fail("PAYLOAD_TOO_LARGE", "Split identifiers exceed the task limit.")
        try:
            return validate_split_integrity(
                inputs["train_ids"], inputs["validation_ids"], inputs["test_ids"]
            )
        except (TypeError, ValueError) as exc:
            raise TaskValidationError("INVALID_DATA", "Dataset split integrity validation failed.") from exc
    _fail("CAPABILITY_UNAVAILABLE", "Requested operation is not supported.")


def execute_task(
    task: dict[str, Any],
    *,
    task_verification_key: bytes,
    result_signing_key: bytes,
    expected_key_id: str,
    result_key_id: str,
    expected_commit: str,
    approval_verifier: Callable[[dict[str, Any], dict[str, Any]], bool],
    consume_nonce: Callable[[str, str], bool],
    now: datetime | None = None,
) -> dict[str, Any]:
    """Verify, authorize, replay-protect, execute and sign a read-only task.

    approval_verifier must check the grant against the host authenticated
    principal and policy service. consume_nonce must atomically persist the
    task_id/nonce pair; an in-memory set is not production replay protection.
    """
    _require_key(task_verification_key)
    _require_key(result_signing_key)
    if not callable(approval_verifier) or not callable(consume_nonce):
        _fail("HOST_POLICY_UNAVAILABLE", "Host approval and replay-protection services are required.")
    if not isinstance(expected_key_id, str) or not KEY_ID_RE.fullmatch(expected_key_id):
        _fail("KEY_UNAVAILABLE", "Host signing-key identifier is invalid.")
    if not isinstance(result_key_id, str) or not KEY_ID_RE.fullmatch(result_key_id):
        _fail("KEY_UNAVAILABLE", "Host result-signing key identifier is invalid.")
    if not isinstance(expected_commit, str) or not SHA_RE.fullmatch(expected_commit):
        _fail("COMMIT_UNAVAILABLE", "Host must pin the full expected source commit.")
    task_bytes = _json_bytes(task)
    if len(task_bytes) > MAX_TASK_BYTES:
        _fail("PAYLOAD_TOO_LARGE", "Task exceeds the 32 KiB dispatch limit.")
    task_snapshot = json.loads(task_bytes)
    _validate_task_shape(task_snapshot)
    if task_snapshot["key_id"] != expected_key_id:
        _fail("INVALID_SIGNATURE", "Task signing-key identifier does not match the host key.")
    if not verify_task_signature(task_snapshot, task_verification_key):
        _fail("INVALID_SIGNATURE", "Task signature verification failed.")
    if task_snapshot["target_commit"] != expected_commit:
        _fail("STALE_COMMIT", "Task target commit does not match the running specialist version.")

    current = now or datetime.now(timezone.utc)
    if current.tzinfo is None or current.utcoffset() is None:
        _fail("HOST_CLOCK_INVALID", "Host clock must be timezone-aware.")
    current = current.astimezone(timezone.utc)
    issued_at = _timestamp(task_snapshot["issued_at"], "issued_at")
    expires_at = _timestamp(task_snapshot["expires_at"], "expires_at")
    if issued_at > current + timedelta(seconds=60):
        _fail("TASK_NOT_YET_VALID", "Task issue time is in the future.")
    if expires_at <= current or expires_at <= issued_at or expires_at - issued_at > MAX_TASK_LIFETIME:
        _fail("TASK_EXPIRED", "Task has expired or exceeds the maximum lifetime.")

    try:
        approval_payload = json.loads(_json_bytes(task_snapshot["approval"]))
        approval_context = {
            "task_id": task_snapshot["task_id"],
            "capability_id": task_snapshot["capability_id"],
            "target_repository": task_snapshot["target_repository"],
            "target_commit": task_snapshot["target_commit"],
            "operation": task_snapshot["operation"],
            "objective": task_snapshot["objective"],
            "issued_at": task_snapshot["issued_at"],
            "expires_at": task_snapshot["expires_at"],
            "nonce": task_snapshot["nonce"],
            "key_id": task_snapshot["key_id"],
            "input_sha256": hashlib.sha256(_json_bytes(task_snapshot["inputs"])).hexdigest(),
        }
        approved = approval_verifier(approval_payload, approval_context)
    except Exception as exc:
        raise TaskValidationError("APPROVAL_CHECK_FAILED", "Host approval verification failed closed.") from exc
    if approved is not True:
        _fail("APPROVAL_REQUIRED", "A valid per-invocation host approval is required.")

    try:
        accepted = consume_nonce(task_snapshot["task_id"], task_snapshot["nonce"])
    except Exception as exc:
        raise TaskValidationError("REPLAY_STORE_UNAVAILABLE", "Atomic replay protection is unavailable.") from exc
    if accepted is not True:
        _fail("REPLAY_DETECTED", "Task identifier or nonce has already been consumed.")

    result_data = _run_operation(task_snapshot["operation"], task_snapshot["inputs"])
    unsigned_result = {
        "schema": RESULT_SCHEMA,
        "task_id": task_snapshot["task_id"],
        "capability_id": CAPABILITY_ID,
        "target_repository": REPOSITORY,
        "source_commit": expected_commit,
        "operation": task_snapshot["operation"],
        "status": "success",
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "key_id": expected_key_id,
        "result_key_id": result_key_id,
        "task_sha256": hashlib.sha256(_json_bytes(_unsigned_task(task_snapshot))).hexdigest(),
        "input_sha256": hashlib.sha256(_json_bytes(task_snapshot["inputs"])).hexdigest(),
        "result": result_data,
    }
    signature = hmac.new(result_signing_key, _json_bytes(unsigned_result), hashlib.sha256).hexdigest()
    return {**unsigned_result, "signature": signature}
