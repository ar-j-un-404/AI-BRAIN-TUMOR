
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


REGION_ALIASES = {
    "wt": ("wt", "whole tumor", "whole tumour"),
    "tc": ("tc", "tumor core", "tumour core"),
    "et": ("et", "enhancing tumor", "enhancing tumour"),
    "whole_tumor": ("wt", "whole tumor", "whole tumour"),
    "whole_tumour": ("wt", "whole tumor", "whole tumour"),
    "tumor_core": ("tc", "tumor core", "tumour core"),
    "tumour_core": ("tc", "tumor core", "tumour core"),
    "enhancing_tumor": ("et", "enhancing tumor", "enhancing tumour"),
    "enhancing_tumour": ("et", "enhancing tumor", "enhancing tumour"),
    "edema": ("edema", "oedema"),
    "non_enhancing_tumor": (
        "non-enhancing tumor",
        "non-enhancing tumour",
    ),
}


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


def _get_sentence(response: str, start: int, end: int) -> str:
    sentence_start = max(
        response.rfind(".", 0, start),
        response.rfind("!", 0, start),
        response.rfind("?", 0, start),
        response.rfind("\n", 0, start),
    ) + 1

    endings = [
        position
        for position in (
            response.find(".", end),
            response.find("!", end),
            response.find("?", end),
            response.find("\n", end),
        )
        if position != -1
    ]

    sentence_end = min(endings) if endings else len(response)

    return response[sentence_start:sentence_end].lower()


def _path_matches_response(
    response: str,
    start: int,
    end: int,
    path: tuple[str, ...],
) -> bool:
    """Check that the response names the correct anatomical region."""

    path_regions = [
        key for key in path if key in REGION_ALIASES
    ]

    if not path_regions:
        return True

    sentence = _get_sentence(response, start, end)

    for region in path_regions:
        aliases = REGION_ALIASES[region]

        if not any(
            re.search(
                r"(?<!\w)" + re.escape(alias) + r"(?!\w)",
                sentence,
            )
            for alias in aliases
        ):
            return False

    return True



def _path_matches_metric(
    path: tuple[str, ...],
    sentence: str,
    required_keys: set[str],
) -> bool:
    """Match a numerical claim to its correct result category."""

    path_set = set(path)

    volume_keys = {
        "volume_ml",
        "prediction_volume_ml",
        "reference_volume_ml",
    }

    if required_keys.intersection(volume_keys):
        is_sure3d_claim = bool(
    re.search(
        r"\b(?:predicted|estimated)\b.*\berror\b"
        r"|\babsolute\s+error\b"
        r"|\bsure[- ]?3d\b",
        sentence,
    )
)

        if is_sure3d_claim:
            return "sure3d" in path_set or "prediction_volume_ml" in path_set

        if "segmentation" in path_set:
            return True

        if "sure3d" in path_set:
            return False

        return bool(path_set.intersection(volume_keys))

    return any(key in path_set for key in required_keys)

def validate_numeric_claims(
    response: str,
    context: dict[str, Any],
) -> None:
    """Validate reported MRI measurements and quantitative metrics."""

    numeric_paths = _collect_numeric_paths(context)

    metric_terms = {
        "volume": {
            "volume_ml",
            "prediction_volume_ml",
            "reference_volume_ml",
        },
        "dice": {"dice"},
        "voxel count": {"voxel_count"},
        "component count": {"component_count"},
    }

    for match in NUMBER_PATTERN.finditer(response):
        sentence = _get_sentence(
            response,
            match.start(),
            match.end(),
        )

        required_keys = set()

        if re.search(r"\b(?:mL|ml)\b", sentence):
            required_keys.update(metric_terms["volume"])

        if "volume" in sentence:
            required_keys.update(metric_terms["volume"])

        if "dice" in sentence:
            required_keys.update(metric_terms["dice"])

        if "voxel count" in sentence:
            required_keys.update(metric_terms["voxel count"])

        if "component count" in sentence:
            required_keys.update(metric_terms["component count"])

        if not required_keys:
            continue

        number = round(float(match.group()), 6)

        decimal_places = (
            len(match.group().split(".")[1])
            if "." in match.group()
            else 0
        )

        tolerance = 10 ** (-decimal_places)

        matching_paths = []

        for context_number, paths in numeric_paths.items():
            if abs(context_number - number) >= tolerance:
                continue

            for path in paths:
                if not _path_matches_metric(
                    path,
                    sentence,
                    required_keys,
                ):
                    continue

                if not _path_matches_response(
                    response,
                    match.start(),
                    match.end(),
                    path,
                ):
                    continue

                matching_paths.append(path)

        if not matching_paths:
            raise ValueError(
                f"Unsupported numerical value detected: {number}"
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
            raise ValueError(
                "Unsupported SURE-3D interpretation detected."
            )

    if context is not None:
        validate_analysis_context(context)
        validate_numeric_claims(cleaned, context)

    if DISCLAIMER.lower() not in cleaned.lower():
        cleaned += "\n\n" + DISCLAIMER

    return cleaned
