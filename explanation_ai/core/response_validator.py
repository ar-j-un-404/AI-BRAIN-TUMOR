
import json
import re
from typing import Any

DISCLAIMER = (
    "Research and educational assistance only. "
    "This AI output is not a medical diagnosis. "
    "Consult a qualified medical professional for clinical decisions."
)

PROHIBITED_CLAIMS = [
    r"\bdefinitely\s+(?:has|have)\s+cancer\b",
    r"\bconfirmed\s+cancer\b",
    r"\bguaranteed\s+diagnosis\b",
    r"\b100%\s+(?:cancer|tumou?r)\b",
    r"\b(?:the\s+)?tumou?r\s+is\s+(?:malignant|benign)\b",
    r"\b(?:confirms?|proves?)\s+(?:malignancy|cancer)\b",
    r"\b(?:most|highly)\s+aggressive\s+(?:tumou?r|cancer)\b",
    r"\b(?:will|is going to)\s+(?:respond|progress|spread)\b",
]

UNSUPPORTED_ERROR_INTERVALS = [
    r"±\s*\d+(?:\.\d+)?\s*m[lL]\b",
    r"\b(?:could|may|might)\s+fall\s+between\b",
    r"\b(?:possible|predicted|estimated)\s+(?:true\s+)?volume\s+range\b",
    r"\b(?:between|from)\s+\d+(?:\.\d+)?\s*(?:and|to|-)\s*\d+(?:\.\d+)?\s*m[lL]\b",
]

PROHIBITED_SURE3D_INTERPRETATIONS = [
    r"\b(?:confidence|uncertainty)\s+(?:interval|score|percentage|probability)\b",
    r"\bconfidence\s+level\b",
    r"\bprobability\s+of\s+(?:error|accuracy)\b",
]

REQUIRED_CONTEXT_FIELDS = ("analysis_id", "model_version")

NUMBER_PATTERN = re.compile(
    r"(?<![\w.])-?\d+(?:\.\d+)?"
)

MEASUREMENT_PATTERN = re.compile(
    r"(?<![\w.])\d+(?:\.\d+)?\s*"
    r"(?:mL|ml|mm|cm|mm3|cm3|mm³|cm³|%|percent)\b",
    re.IGNORECASE,
)


def validate_analysis_context(context: dict[str, Any]) -> None:
    if not isinstance(context, dict):
        raise TypeError("Analysis context must be a dictionary.")

    for field in REQUIRED_CONTEXT_FIELDS:
        value = context.get(field)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(
                f"Missing or invalid analysis context field: {field}"
            )


def _collect_numeric_paths(
    value: Any,
    path: tuple[str, ...] = (),
) -> dict[float, list[tuple[str, ...]]]:
    """Collect numeric values together with their context paths."""

    result = {}

    if isinstance(value, bool) or value is None:
        return result

    if isinstance(value, (int, float)):
        number = round(float(value), 6)
        result.setdefault(number, []).append(path)
        return result

    if isinstance(value, dict):
        for key, item in value.items():
            child = _collect_numeric_paths(
                item,
                path + (str(key).lower(),),
            )

            for number, paths in child.items():
                result.setdefault(number, []).extend(paths)

    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            child = _collect_numeric_paths(
                item,
                path + (str(index),),
            )

            for number, paths in child.items():
                result.setdefault(number, []).extend(paths)

    return result



def _path_matches_response(
    response: str,
    start: int,
    end: int,
    path: tuple[str, ...],
) -> bool:
    """Check region labels in the sentence containing the number."""

    region_aliases = {
        "wt": ("wt", "whole tumor", "whole tumour"),
        "tc": ("tc", "tumor core", "tumour core"),
        "et": ("et", "enhancing tumor", "enhancing tumour"),
    }

    region_keys = {
        "wt", "tc", "et",
        "whole_tumor", "whole_tumour",
        "tumor_core", "tumour_core",
        "enhancing_tumor", "enhancing_tumour",
    }

    path_regions = [
        key for key in path if key in region_keys
    ]

    if not path_regions:
        return True

    # Restrict matching to the sentence containing this number.
    sentence_start = max(
        response.rfind(".", 0, start),
        response.rfind("!", 0, start),
        response.rfind("?", 0, start),
        response.rfind("\n", 0, start),
    ) + 1

    endings = [
        position for position in (
            response.find(".", end),
            response.find("!", end),
            response.find("?", end),
            response.find("\n", end),
        )
        if position != -1
    ]

    sentence_end = min(endings) if endings else len(response)
    sentence = response[sentence_start:sentence_end].lower()

    for region in path_regions:
        aliases = region_aliases.get(
            region,
            (region.replace("_", " "),),
        )

        if not any(
            re.search(
                r"(?<!\w)" + re.escape(alias) + r"(?!\w)",
                sentence,
            )
            for alias in aliases
        ):
            return False

    return True


def validate_numeric_claims(
    response: str,
    context: dict[str, Any],
) -> None:
    """Validate numerical MRI measurements and region-specific claims."""

    numeric_paths = _collect_numeric_paths(context)

    region_terms = (
        "wt", "whole tumor", "whole tumour",
        "tc", "tumor core", "tumour core",
        "et", "enhancing tumor", "enhancing tumour",
    )

    measurement_units = re.compile(
        r"\b(?:mL|ml|mm|cm|mm3|cm3|mm³|cm³|%)\b",
        re.IGNORECASE,
    )

    for match in NUMBER_PATTERN.finditer(response):
        number = round(float(match.group()), 6)

        sentence_start = max(
            response.rfind(".", 0, match.start()),
            response.rfind("!", 0, match.start()),
            response.rfind("?", 0, match.start()),
            response.rfind("\n", 0, match.start()),
        ) + 1

        endings = [
            position for position in (
                response.find(".", match.end()),
                response.find("!", match.end()),
                response.find("?", match.end()),
                response.find("\n", match.end()),
            )
            if position != -1
        ]

        sentence_end = min(endings) if endings else len(response)
        sentence = response[sentence_start:sentence_end].lower()

        has_measurement_unit = bool(
            measurement_units.search(sentence)
        )

        has_region_label = any(
            re.search(
                r"(?<!\w)" + re.escape(term) + r"(?!\w)",
                sentence,
            )
            for term in region_terms
        )

        if not has_measurement_unit and not has_region_label:
            continue

        matching_paths = numeric_paths.get(number)

        if not matching_paths:
            raise ValueError(
                f"Unsupported numerical value detected: {number}"
            )

        if not any(
            _path_matches_response(
                response,
                match.start(),
                match.end(),
                path,
            )
            for path in matching_paths
        ):
            raise ValueError(
                f"Numerical value {number} is not associated "
                "with the correct context label."
            )

def validate_response(
    response: str,
    context: dict[str, Any] | None = None,
) -> str:
    if not isinstance(response, str) or not response.strip():
        raise ValueError("The AI returned an empty response.")

    cleaned = response.strip()

    for pattern in PROHIBITED_CLAIMS:
        if re.search(pattern, cleaned, re.IGNORECASE):
            raise ValueError("Unsupported medical claim detected.")

    for pattern in UNSUPPORTED_ERROR_INTERVALS:
        if re.search(pattern, cleaned, re.IGNORECASE):
            raise ValueError("Unsupported numerical interval detected.")

    for pattern in PROHIBITED_SURE3D_INTERPRETATIONS:
        if re.search(pattern, cleaned, re.IGNORECASE):
            raise ValueError("Unsupported SURE-3D interpretation detected.")

    if context is not None:
        validate_analysis_context(context)
        validate_numeric_claims(cleaned, context)

    if DISCLAIMER.lower() not in cleaned.lower():
        cleaned += "\n\n" + DISCLAIMER

    return cleaned
