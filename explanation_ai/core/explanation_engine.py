from ..providers.ollama_provider import OllamaProvider
from .context_builder import build_analysis_context
from .prompt_manager import (
    SYSTEM_PROMPT,
    build_explanation_prompt,
    build_chat_prompt,
)
from .response_validator import (
    validate_analysis_context,
    validate_response,
)


class ExplanationEngine:
    def __init__(self, provider=None):
        self.provider = provider or OllamaProvider()

    def is_available(self):
        return self.provider.is_available()

    def explain(self, context):
        validate_analysis_context(context)

        prompt = build_explanation_prompt(context)

        response = self.provider.generate(
            prompt=prompt,
            system_prompt=SYSTEM_PROMPT,
            temperature=0.2,
            max_tokens=1500,
        )

        return validate_response(response, context=context)

    def chat(self, context, question):
        validate_analysis_context(context)

        prompt = build_chat_prompt(context, question)

        response = self.provider.generate(
            prompt=prompt,
            system_prompt=SYSTEM_PROMPT,
            temperature=0.2,
            max_tokens=1200,
        )

        return validate_response(response, context=context)

    def create_context(
        self,
        analysis_id,
        model_version,
        results,
        metadata=None,
    ):
        return build_analysis_context(
            analysis_id=analysis_id,
            model_version=model_version,
            results=results,
            metadata=metadata,
        )