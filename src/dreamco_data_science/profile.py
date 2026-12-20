"""Bounded, deterministic dataset profiling with privacy-aware summaries."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import hmac
import json
import math
from typing import Any, Iterable

SCHEMA = "dreamco.buddy_envelope.v1"
MAX_PROFILE_ROWS = 100_000
MAX_PROFILE_COLUMNS = 500
MAX_PROFILE_CELLS = 2_000_000
MAX_DISTINCT_PER_COLUMN = 2_000
MAX_DISTINCT_TOTAL = 50_000
MAX_STRING_LENGTH = 8_192
MAX_PROFILE_VALUE_BYTES = 8 * 1024 * 1024
MAX_COLUMN_NAME_LENGTH = 256
SENSITIVE_NAME_PARTS = (
    "email", "phone", "mobile", "ssn", "social_security", "address",
    "birth", "dob", "token", "secret", "password", "credential",
    "account_number", "customer_name", "person_name", "salary", "income",
    "medical", "diagnosis", "health_record", "postal", "zip_code", "latitude", "longitude",
    "location", "race", "ethnicity", "religion", "sexual_orientation",
)


@dataclass(frozen=True)
class DatasetProfile:
    row_count: int
    column_count: int
    columns: dict[str, dict[str, Any]]
    duplicate_rows: int
    schema_sha256: str
    missing_required_fields: list[str]
    rows_missing_required_fields: int


@dataclass(frozen=True)
class BuddyEnvelope:
    task_id: str
    target_repository: str
    objective: str
    issued_at: str
    inputs: dict[str, Any]
    signature: str = ""
    schema: str = SCHEMA


def _canonical(envelope: BuddyEnvelope) -> bytes:
    data = asdict(envelope)
    data.pop("signature", None)
    return json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def sign_envelope(envelope: BuddyEnvelope, key: bytes) -> BuddyEnvelope:
    """Legacy envelope signer; new dispatches should use adapter.sign_task."""
    if not isinstance(key, bytes) or len(key) < 32:
        raise ValueError("HMAC key must contain at least 32 bytes")
    signature = hmac.new(key, _canonical(envelope), hashlib.sha256).hexdigest()
    return BuddyEnvelope(**{**asdict(envelope), "signature": signature})


def verify_envelope(envelope: BuddyEnvelope, key: bytes, repository: str) -> bool:
    if not isinstance(key, bytes) or len(key) < 32 or envelope.schema != SCHEMA or envelope.target_repository != repository:
        return False
    expected = hmac.new(key, _canonical(envelope), hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, envelope.signature)


def _kind(values: list[Any]) -> str:
    present = [value for value in values if not _is_missing(value)]
    if not present:
        return "unknown"
    if all(isinstance(value, bool) for value in present):
        return "boolean"
    if all(isinstance(value, (int, float)) and not isinstance(value, bool) for value in present):
        return "numeric"
    if all(isinstance(value, str) for value in present):
        return "string"
    return "mixed"


def _is_missing(value: Any) -> bool:
    return value is None or (isinstance(value, str) and not value.strip())


def _is_sensitive(name: str, explicit: set[str]) -> bool:
    lowered = name.casefold()
    return name in explicit or any(part in lowered for part in SENSITIVE_NAME_PARTS)


def _validated_rows(rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    if isinstance(rows, (str, bytes, dict)):
        raise ValueError("rows must be an iterable of row objects")
    data: list[dict[str, Any]] = []
    cells = 0
    value_bytes = 0
    for row in rows:
        if len(data) >= MAX_PROFILE_ROWS:
            raise ValueError("dataset exceeds the row limit")
        if not isinstance(row, dict):
            raise ValueError("every row must be an object")
        cells += len(row)
        if cells > MAX_PROFILE_CELLS:
            raise ValueError("dataset exceeds the total cell limit")
        for key, value in row.items():
            if not isinstance(key, str) or not key.strip() or len(key) > MAX_COLUMN_NAME_LENGTH:
                raise ValueError("column names must be non-empty strings of at most 256 characters")
            if value is not None and not isinstance(value, (str, int, float, bool)):
                raise ValueError("cell values must be scalar JSON values")
            if isinstance(value, float) and not math.isfinite(value):
                raise ValueError("numeric cell values must be finite")
            if isinstance(value, int) and not isinstance(value, bool) and value.bit_length() > 4_096:
                raise ValueError("integer cell value exceeds the numeric size limit")
            if isinstance(value, str):
                if len(value) > MAX_STRING_LENGTH:
                    raise ValueError("cell string exceeds the length limit")
                value_bytes += len(value.encode("utf-8"))
            elif isinstance(value, (int, float, bool)):
                value_bytes += 32
            if value_bytes > MAX_PROFILE_VALUE_BYTES:
                raise ValueError("dataset exceeds the aggregate value-size limit")
        data.append(row)
    return data


def _bounded_field_names(fields: Iterable[str], label: str) -> set[str]:
    if isinstance(fields, (str, bytes)):
        raise ValueError(f"{label} must be an iterable of column names")
    result: set[str] = set()
    for field in fields:
        if not isinstance(field, str) or not field.strip() or len(field) > MAX_COLUMN_NAME_LENGTH:
            raise ValueError(f"{label} must contain non-empty names of at most 256 characters")
        result.add(field)
        if len(result) > MAX_PROFILE_COLUMNS:
            raise ValueError(f"{label} exceeds the column limit")
    return result


def profile_rows(
    rows: Iterable[dict[str, Any]],
    required_fields: Iterable[str] = (),
    sensitive_fields: Iterable[str] = (),
) -> DatasetProfile:
    """Profile in-memory records without returning source-cell values."""
    data = _validated_rows(rows)
    required = _bounded_field_names(required_fields, "required_fields")
    explicit_sensitive = _bounded_field_names(sensitive_fields, "sensitive_fields")

    keys = sorted({key for row in data for key in row})
    if len(keys) > MAX_PROFILE_COLUMNS:
        raise ValueError("dataset exceeds the column limit")

    columns: dict[str, dict[str, Any]] = {}
    distinct_total = 0
    for key in keys:
        values = [row.get(key) for row in data]
        present = [value for value in values if not _is_missing(value)]
        sensitive = _is_sensitive(key, explicit_sensitive)
        profile: dict[str, Any] = {
            "kind": _kind(values),
            "missing_count": len(values) - len(present),
            "missing_rate": (len(values) - len(present)) / len(data) if data else 0.0,
            "sensitive": sensitive,
        }
        if not sensitive:
            seen: set[str] = set()
            capped = False
            for value in present:
                encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
                if encoded in seen:
                    continue
                if len(seen) >= MAX_DISTINCT_PER_COLUMN or distinct_total >= MAX_DISTINCT_TOTAL:
                    capped = True
                    break
                seen.add(encoded)
                distinct_total += 1
            profile["distinct_count"] = len(seen)
            profile["distinct_count_capped"] = capped
            if profile["kind"] == "numeric":
                numeric = [float(value) for value in present]
                profile["numeric_min"] = min(numeric)
                profile["numeric_max"] = max(numeric)
        columns[key] = profile

    fingerprints = set()
    duplicate_rows = 0
    for row in data:
        encoded = json.dumps(row, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
        fingerprint = hashlib.sha256(encoded.encode("utf-8")).digest()
        if fingerprint in fingerprints:
            duplicate_rows += 1
        else:
            fingerprints.add(fingerprint)

    schema_description = {
        key: {"kind": value["kind"], "sensitive": value["sensitive"]}
        for key, value in columns.items()
    }
    schema_hash = hashlib.sha256(
        json.dumps(schema_description, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    missing_required = sorted(required - set(keys))
    rows_missing_required = sum(
        any(_is_missing(row.get(field)) for field in required)
        for row in data
    )
    return DatasetProfile(
        len(data), len(keys), columns, duplicate_rows, schema_hash,
        missing_required, rows_missing_required,
    )


def validate_required_columns(
    rows: Iterable[dict[str, Any]],
    required: set[str],
) -> list[str]:
    data = _validated_rows(rows)
    required_names = _bounded_field_names(required, "required columns")
    present = {key for row in data for key in row}
    return sorted(required_names - present)
