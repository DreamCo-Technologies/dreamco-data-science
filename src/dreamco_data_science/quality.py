import json

def profile_rows(rows, required_fields=()):
    if not rows:
        raise ValueError("dataset must contain at least one row")
    columns = sorted({key for row in rows for key in row})
    missing = {column: sum(row.get(column) in (None, "") for row in rows) for column in columns}
    required_missing = sum(any(row.get(field) in (None, "") for field in required_fields) for row in rows)
    seen = set()
    duplicates = 0
    for row in rows:
        fingerprint = json.dumps(row, sort_keys=True, default=str)
        if fingerprint in seen:
            duplicates += 1
        seen.add(fingerprint)
    return {"rows": len(rows), "columns": columns, "missing_by_column": missing,
            "rows_missing_required_fields": required_missing, "duplicate_rows": duplicates}
