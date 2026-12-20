"""DreamCo data science profiling, analytics and governed Buddy adapter."""
from .profile import BuddyEnvelope, DatasetProfile, profile_rows, sign_envelope, validate_required_columns, verify_envelope
from .analytics import (
    detect_iqr_outliers, pearson_correlation, quantile, summarize,
    validate_numeric, validate_split_integrity, welch_group_comparison,
)
from .adapter import (
    TaskValidationError,
    execute_task,
    sign_task,
    verify_result_signature,
    verify_task_signature,
)

__all__ = [
    "BuddyEnvelope", "DatasetProfile", "profile_rows", "sign_envelope",
    "validate_required_columns", "verify_envelope", "pearson_correlation",
    "quantile", "summarize", "validate_numeric", "validate_split_integrity",
    "welch_group_comparison", "detect_iqr_outliers",
    "TaskValidationError", "execute_task", "sign_task",
    "verify_result_signature", "verify_task_signature",
]
