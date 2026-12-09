import pytest

from explanation_ai.core.context_builder import build_analysis_context
from explanation_ai.core.explanation_engine import ExplanationEngine
from explanation_ai.core.response_validator import (
    validate_analysis_context,
    validate_numeric_claims,
    validate_response,
)


@pytest.fixture
def sample_context():
    return build_analysis_context(
        analysis_id="test-001",
        model_version="SURE-3D-random-forest-v1",
        results={
            "segmentation": {
                "WT": 108.06,
                "TC": 6.43,
                "ET": 4.27,
            },
            "sure3d": {
                "WT": 21.53,
                "TC": 10.99,
                "ET": 3.35,
            },
        },
    )


def test_context_builder_creates_valid_context(sample_context):
    assert sample_context["analysis_id"] == "test-001"
    assert sample_context["model_version"] == "SURE-3D-random-forest-v1"
    validate_analysis_context(sample_context)


def test_context_builder_rejects_invalid_results():
    with pytest.raises(TypeError):
        build_analysis_context(
            "test-001",
            "model-v1",
            results="invalid",
        )


def test_context_builder_converts_non_finite_numbers():
    context = build_analysis_context(
        "test-001",
        "model-v1",
        {"value": float("nan")},
    )
    assert context["results"]["value"] is None


def test_validator_rejects_missing_analysis_id():
    with pytest.raises(ValueError):
        validate_analysis_context({
            "analysis_id": "",
            "model_version": "model-v1",
        })


def test_validator_rejects_unsafe_medical_claim():
    with pytest.raises(ValueError):
        validate_response("The tumour is malignant.")


def test_validator_rejects_unsupported_sure3d_claim():
    with pytest.raises(ValueError):
        validate_response("This is a confidence interval.")


def test_validator_rejects_invented_volume_range():
    with pytest.raises(ValueError):
        validate_response(
            "The true volume could fall between 86 and 129 mL."
        )


def test_validator_accepts_safe_explanation():
    response = validate_response(
        "SURE-3D predicts an absolute segmentation-volume error."
    )
    assert "not a medical diagnosis" in response.lower()


def test_validator_accepts_real_measurement(sample_context):
    validate_numeric_claims(
        "The WT volume is 108.06 mL.",
        sample_context,
    )


def test_validator_rejects_invented_measurement(sample_context):
    with pytest.raises(ValueError):
        validate_numeric_claims(
            "The WT volume is 135.7 mL.",
            sample_context,
        )


def test_validator_accepts_real_sure3d_estimate(sample_context):
    validate_numeric_claims(
        "The predicted WT error is 21.53 mL.",
        sample_context,
    )


def test_validator_rejects_invented_sure3d_estimate(sample_context):
    with pytest.raises(ValueError):
        validate_numeric_claims(
            "The predicted WT error is 35.7 mL.",
            sample_context,
        )


def test_engine_uses_mock_provider(sample_context):
    class MockProvider:
        def generate(self, **kwargs):
            return "The WT volume is 108.06 mL."

        def is_available(self):
            return True

    engine = ExplanationEngine(provider=MockProvider())

    assert engine.is_available()
    result = engine.chat(sample_context, "What is the WT volume?")
    assert "108.06 mL" in result


def test_engine_rejects_mocked_invented_value(sample_context):
    class MockProvider:
        def generate(self, **kwargs):
            return "The WT volume is 135.7 mL."

        def is_available(self):
            return True

    engine = ExplanationEngine(provider=MockProvider())

    with pytest.raises(ValueError):
        engine.chat(sample_context, "What is the WT volume?")


def test_engine_rejects_empty_question(sample_context):
    class MockProvider:
        def generate(self, **kwargs):
            return "Safe explanation."

        def is_available(self):
            return True

    engine = ExplanationEngine(provider=MockProvider())

    with pytest.raises(ValueError):
        engine.chat(sample_context, "")


def test_validator_accepts_correct_region_values(sample_context):
    response = (
        "WT volume is 108.06 mL. "
        "TC volume is 6.43 mL. "
        "ET volume is 4.27 mL."
    )

    validate_numeric_claims(response, sample_context)


def test_validator_rejects_swapped_wt_and_tc_values(sample_context):
    response = (
        "WT volume is 6.43 mL. "
        "TC volume is 108.06 mL."
    )

    with pytest.raises(ValueError):
        validate_numeric_claims(response, sample_context)


def test_validator_rejects_wrong_et_value(sample_context):
    response = "ET volume is 6.43 mL."

    with pytest.raises(ValueError):
        validate_numeric_claims(response, sample_context)


def test_validator_accepts_correct_sure3d_region_values(sample_context):
    response = (
        "WT predicted error is 21.53 mL. "
        "TC predicted error is 10.99 mL. "
        "ET predicted error is 3.35 mL."
    )

    validate_numeric_claims(response, sample_context)


def test_validator_rejects_swapped_sure3d_values(sample_context):
    response = (
        "WT predicted error is 10.99 mL. "
        "TC predicted error is 21.53 mL."
    )

    with pytest.raises(ValueError):
        validate_numeric_claims(response, sample_context)