"""Authenticated HTTP runtime for the bounded Data Science specialist adapter.

The application supplies its authenticated principal, managed HMAC keys and
approval policy. SQLiteNonceStore provides atomic, durable replay protection
for a single host; multi-instance deployments should inject a shared database
consumer implementing the same callable contract.
"""
from __future__ import annotations

from contextlib import closing
import json
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import os
from pathlib import Path
import re
import sqlite3
from typing import Any, Callable

from fastapi import APIRouter, Depends, HTTPException, Request

from .adapter import MAX_TASK_BYTES, TaskValidationError, execute_task


class SQLiteNonceStore:
    """Atomic persistent one-time task/nonce consumer for a single-host runtime."""

    def __init__(self, db_path: str | Path, *, retention_days: int = 30) -> None:
        if (
            isinstance(retention_days, bool)
            or not isinstance(retention_days, int)
            or not 1 <= retention_days <= 365
        ):
            raise ValueError("retention_days must be an integer from 1 to 365")
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(self.db_path.parent, 0o700)
        except OSError:
            pass
        self.retention_days = retention_days
        with closing(self._connect()) as db:
            db.execute("""
                CREATE TABLE IF NOT EXISTS consumed_nonces(
                    task_id TEXT PRIMARY KEY,
                    nonce TEXT NOT NULL UNIQUE,
                    consumed_at TEXT NOT NULL
                )
            """)
            db.commit()
        try:
            os.chmod(self.db_path, 0o600)
        except OSError:
            pass

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(str(self.db_path), timeout=15)
        db.execute("PRAGMA busy_timeout=15000")
        db.execute("PRAGMA secure_delete=ON")
        return db

    def consume(self, task_id: str, nonce: str) -> bool:
        if not isinstance(task_id, str) or not task_id or len(task_id) > 128:
            raise ValueError("task_id is invalid")
        if not isinstance(nonce, str) or not re.fullmatch(r"[A-Za-z0-9_-]{16,128}", nonce):
            raise ValueError("nonce is invalid")
        now = datetime.now(timezone.utc)
        cutoff = (now - timedelta(days=self.retention_days)).isoformat()
        with closing(self._connect()) as db:
            try:
                db.execute("BEGIN IMMEDIATE")
                db.execute("DELETE FROM consumed_nonces WHERE consumed_at <= ?", (cutoff,))
                db.execute(
                    "INSERT INTO consumed_nonces(task_id,nonce,consumed_at) VALUES(?,?,?)",
                    (task_id, nonce, now.isoformat()),
                )
                db.commit()
                return True
            except sqlite3.IntegrityError:
                db.rollback()
                return False
            except BaseException:
                db.rollback()
                raise


@dataclass(frozen=True)
class AdapterRuntime:
    """Host-controlled policy and key material for one adapter invocation."""

    task_verification_key: bytes
    expected_key_id: str
    result_signing_key: bytes
    result_key_id: str
    expected_commit: str
    approval_verifier: Callable[[Any, dict[str, Any], dict[str, Any]], bool]
    consume_nonce: Callable[[str, str], bool]


def _http_status_for(code: str) -> int:
    if code in {"APPROVAL_REQUIRED", "INVALID_SIGNATURE"}:
        return 403
    if code in {"REPLAY_DETECTED", "STALE_COMMIT"}:
        return 409
    if code in {
        "KEY_UNAVAILABLE", "HOST_POLICY_UNAVAILABLE", "REPLAY_STORE_UNAVAILABLE",
        "COMMIT_UNAVAILABLE", "APPROVAL_CHECK_FAILED", "HOST_CLOCK_INVALID",
    }:
        return 503
    return 422


def create_adapter_router(
    *,
    principal_dependency: Callable[..., Any],
    runtime_dependency: Callable[..., AdapterRuntime],
) -> APIRouter:
    """Create a router that cannot execute without host authentication and policy."""
    if not callable(principal_dependency) or not callable(runtime_dependency):
        raise ValueError("Authenticated principal and runtime dependencies are required.")

    router = APIRouter(prefix="/internal/v1/data-science", tags=["DreamCo Data Science"])

    @router.post("/execute")
    async def execute(
        request: Request,
        principal: Any = Depends(principal_dependency),
        runtime: AdapterRuntime = Depends(runtime_dependency),
    ) -> dict[str, Any]:
        if request.headers.get("content-type", "").split(";", 1)[0].strip().lower() != "application/json":
            raise HTTPException(status_code=415, detail={"code": "JSON_REQUIRED"})
        content_length = request.headers.get("content-length")
        if content_length is not None:
            try:
                declared_length = int(content_length)
            except ValueError:
                raise HTTPException(status_code=400, detail={"code": "INVALID_CONTENT_LENGTH"})
            if declared_length < 0 or declared_length > MAX_TASK_BYTES:
                raise HTTPException(status_code=413, detail={"code": "PAYLOAD_TOO_LARGE"})
        raw_buffer = bytearray()
        async for chunk in request.stream():
            raw_buffer.extend(chunk)
            if len(raw_buffer) > MAX_TASK_BYTES:
                raise HTTPException(status_code=413, detail={"code": "PAYLOAD_TOO_LARGE"})
        raw = bytes(raw_buffer)

        def unique_object(pairs):
            result = {}
            for key, value in pairs:
                if key in result:
                    raise ValueError("duplicate JSON object key")
                result[key] = value
            return result

        def reject_constant(value):
            raise ValueError(f"non-finite JSON number: {value}")

        try:
            task = json.loads(
                raw.decode("utf-8"),
                object_pairs_hook=unique_object,
                parse_constant=reject_constant,
            )
        except (UnicodeDecodeError, json.JSONDecodeError, ValueError, RecursionError):
            raise HTTPException(status_code=422, detail={"code": "INVALID_REQUEST"})
        if (
            not isinstance(getattr(principal, "tenant_id", None), str)
            or not principal.tenant_id.strip()
            or not isinstance(getattr(principal, "user_id", None), str)
            or not principal.user_id.strip()
        ):
            raise HTTPException(status_code=401, detail={"code": "AUTHENTICATED_PRINCIPAL_REQUIRED"})
        if not isinstance(runtime, AdapterRuntime):
            raise HTTPException(status_code=503, detail={"code": "RUNTIME_UNAVAILABLE"})
        if not isinstance(task, dict) or not isinstance(task.get("key_id"), str):
            raise HTTPException(status_code=422, detail={"code": "INVALID_REQUEST"})
        try:
            return execute_task(
                task,
                task_verification_key=runtime.task_verification_key,
                result_signing_key=runtime.result_signing_key,
                expected_key_id=runtime.expected_key_id,
                result_key_id=runtime.result_key_id,
                expected_commit=runtime.expected_commit,
                approval_verifier=lambda approval, context: runtime.approval_verifier(
                    principal, approval, context
                ),
                consume_nonce=runtime.consume_nonce,
            )
        except TaskValidationError as exc:
            raise HTTPException(
                status_code=_http_status_for(exc.code),
                detail={"code": exc.code},
            ) from exc

    return router
