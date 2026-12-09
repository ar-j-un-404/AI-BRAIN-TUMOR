
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import streamlit as st

from explanation_ai.core.explanation_engine import ExplanationEngine
from quantification import quantify_segmentation


def _safe_summary(value: Any, depth: int = 0) -> Any:
    if depth > 5:
        return None

    if value is None or isinstance(value, (str, bool, int)):
        return value

    if isinstance(value, float):
        return value if value == value and abs(value) != float("inf") else None

    if isinstance(value, Path):
        return value.name

    if hasattr(value, "shape") or hasattr(value, "dtype"):
        return None

    if isinstance(value, dict):
        cleaned = {}

        for key, item in value.items():
            name = str(key)
            lowered = name.lower()

            if any(term in lowered for term in (
                "heatmap",
                "image_data",
                "raw_image",
                "mask_data",
                "segmentation_array",
                "nifti_data",
                "tensor",
            )):
                continue

            safe_item = _safe_summary(item, depth + 1)

            if safe_item is not None:
                cleaned[name] = safe_item

        return cleaned

    if isinstance(value, (list, tuple)):
        return [
            item for item in (
                _safe_summary(element, depth + 1)
                for element in value[:100]
            )
            if item is not None
        ]

    return str(value)[:300]


def build_dashboard_context() -> dict | None:
    segmentation = st.session_state.get("seg_results") or {}
    bundle = st.session_state.get("seg_bundle")
    classification = st.session_state.get("classification_result")
    case = st.session_state.get("seg_case")

    if not segmentation and not bundle and not classification:
        return None

    bundle_summary = {}

    if isinstance(bundle, dict):
        extra = bundle.get("extra")

        if isinstance(extra, dict):
            bundle_summary = _safe_summary(extra)

    segmentation_summary = {}

    for name, result in segmentation.items():
        if not isinstance(result, dict):
            continue

        entry = {
            "model_information": _safe_summary(result.get("info")),
            "job": (
                Path(result["job"]).name
                if result.get("job")
                else None
            ),
        }

        prediction = result.get("pred")

        if prediction is None or not isinstance(case, dict):
            entry["quantification_status"] = (
                "Prediction or scan unavailable"
            )
            segmentation_summary[name] = entry
            continue

        affine = case.get("affine")

        if affine is None:
            entry["quantification_status"] = "Affine unavailable"
            segmentation_summary[name] = entry
            continue

        try:
            advanced = quantify_segmentation(
                prediction,
                affine,
                case.get("reference"),
            )

            entry["tumour_quantification"] = {
                "units": advanced["units"],
                "voxel_volume_mm3": advanced["voxel_volume_mm3"],
                "segmentation_shape": advanced["segmentation_shape"],
                "labels": {
                    label: {
                        "label": data["label"],
                        "voxel_count": data["voxel_count"],
                        "volume_ml": data["volume_ml"],
                        "component_count": data["components"]["component_count"],
                        "largest_component": data["components"]["largest_component"],
                    }
                    for label, data in advanced["labels"].items()
                },
                "regions": {
                    region: {
                        "included_labels": data["included_labels"],
                        "voxel_count": data["voxel_count"],
                        "volume_ml": data["volume_ml"],
                        "component_count": data["components"]["component_count"],
                        "largest_component": data["components"]["largest_component"],
                    }
                    for region, data in advanced["regions"].items()
                },
            }

            if "reference_regions" in advanced:
                entry["reference_comparison"] = (
                    advanced["reference_regions"]
                )

            entry["quantification_status"] = "success"

        except (ValueError, TypeError, KeyError) as exc:
            entry["quantification_status"] = "failed"
            entry["quantification_error"] = str(exc)

        segmentation_summary[name] = entry

    results = {
        "segmentation_results": segmentation_summary,
        "analysis_metadata": bundle_summary,
        "classification_result": _safe_summary(classification),
        "gradcam_target": st.session_state.get("xai_heatmap_target"),
    }

    description = st.session_state.get(
        "seg_description",
        "Current dashboard analysis",
    )

    return {
        "analysis_id": str(description),
        "model_version": "Current dashboard model outputs",
        "results": results,
        "metadata": {
            "created_at": datetime.now(timezone.utc).isoformat(),
            "source": "AI-BRAIN-TUMOR Streamlit dashboard",
            "data_scope": "Current session outputs only",
        },
    }


def render_explanation_ai() -> None:
    st.header("Explanation AI")

    st.caption(
        "Research assistance for interpreting the currently loaded "
        "MRI analysis outputs. This feature does not provide a diagnosis."
    )

    context = build_dashboard_context()

    if context is None:
        st.info(
            "Run an MRI segmentation or T1 classification analysis "
            "first. Explanation AI will then use the available results."
        )
        return

    with st.expander("Analysis context supplied to Explanation AI"):
        st.json(context)

    if "explanation_ai_engine" not in st.session_state:
        st.session_state.explanation_ai_engine = ExplanationEngine()

    engine = st.session_state.explanation_ai_engine

    if not engine.is_available():
        st.warning(
            "Ollama is not currently available. Start Ollama and ensure "
            "the configured model is installed before generating explanations."
        )
        return

    st.subheader("Automatic explanation")

    if st.button(
        "Generate analysis explanation",
        key="generate_analysis_explanation",
    ):
        with st.spinner("Generating explanation with the local model..."):
            try:
                st.session_state.explanation_ai_result = engine.explain(
                    context
                )

                st.session_state.explanation_ai_context_id = (
                    context["analysis_id"]
                )

            except Exception as exc:
                st.error(f"Explanation generation failed: {exc}")

    current_result = st.session_state.get("explanation_ai_result")

    if (
        current_result
        and st.session_state.get("explanation_ai_context_id")
        == context["analysis_id"]
    ):
        st.markdown(current_result)

        st.download_button(
            "Download explanation",
            data=current_result,
            file_name="brain_tumor_analysis_explanation.txt",
            mime="text/plain",
            key="download_analysis_explanation",
        )

    st.divider()
    st.subheader("Ask about this analysis")

    if "explanation_ai_chat" not in st.session_state:
        st.session_state.explanation_ai_chat = []

    for message in st.session_state.explanation_ai_chat:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    question = st.chat_input(
        "Ask a question about the current analysis...",
        key="explanation_ai_question",
    )

    if question:
        st.session_state.explanation_ai_chat.append({
            "role": "user",
            "content": question,
        })

        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    answer = engine.chat(context, question)
                    st.markdown(answer)

                    st.session_state.explanation_ai_chat.append({
                        "role": "assistant",
                        "content": answer,
                    })

                except Exception as exc:
                    st.error(f"Chat response failed: {exc}")
