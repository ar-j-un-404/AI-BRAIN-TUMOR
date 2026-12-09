import json
import math
from datetime import date, datetime
from typing import Any

from .response_validator import validate_analysis_context


def _make_json_safe(value: Any) -> Any:
    """Convert supported values into safe JSON-compatible data."""

    if value is None or isinstance(value, (str, bool, int)):
        return value

    if isinstance(value, float):
        return value if math.isfinite(value) else None

    if isinstance(value, (date, datetime)):
        return value.isoformat()

    if hasattr(value, "item"):
        return _make_json_safe(value.item())

    if hasattr(value, "tolist"):
        return _make_json_safe(value.tolist())

    if isinstance(value, dict):
        return {
            str(key): _make_json_safe(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple)):
        return [_make_json_safe(item) for item in value]

    return str(value)


def build_analysis_context(
    analysis_id: str,
    model_version: str,
    results: dict,
    metadata: dict | None = None,
) -> dict:
    """
    Build a structured, read-only context for the explanation AI.

    Results are preserved as supplied; this function does not
    recalculate or modify model predictions.
    """

    if not isinstance(results, dict):
        raise TypeError("Analysis results must be a dictionary.")

    if metadata is not None and not isinstance(metadata, dict):
        raise TypeError("Metadata must be a dictionary.")

    context = {
        "analysis_id": str(analysis_id).strip(),
        "model_version": str(model_version).strip(),
        "results": _make_json_safe(results),
        "metadata": _make_json_safe(metadata or {}),
    }

    validate_analysis_context(context)

    # Ensure the complete context can be serialized.
    json.dumps(context, allow_nan=False)

    return context