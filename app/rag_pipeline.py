"""Retrieval-augmented generation pipeline for startup recommendations."""

from __future__ import annotations

import json
import logging
import os
from typing import Any, Dict, List, Optional, Protocol, Sequence, Union

import requests

from app.embeddings import EmbeddingService
from app.schemas import (
    IdeaSearchResult,
    Recommendation,
    RecommendationRequest,
    RecommendationResponse,
    StartupIdea,
)
from app.vector_store import VectorStoreClient

logger = logging.getLogger(__name__)

StartupLike = Union[IdeaSearchResult, StartupIdea, Dict[str, Any], str]

PROMPT_TEMPLATE = (
    "User profile: {profile}\n"
    "Similar startup ideas:\n"
    "{ideas}\n"
    "Generate a unique startup idea with:\n\n"
    "Problem\n\n"
    "Solution\n\n"
    "Target Market\n\n"
    "Revenue Model\n\n"
    "Tech Stack\n"
    "Respond in JSON using the keys problem, solution, target_market, revenue_model, tech_stack."
)


class PromptBuilder:
    """Creates the structured prompt expected by the LLM."""

    def build(self, user_profile: str, retrieved_startups: Sequence[StartupLike]) -> str:
        profile = user_profile.strip() or "No profile provided."
        ideas_block = self._render_startup_block(retrieved_startups)
        return PROMPT_TEMPLATE.format(profile=profile, ideas=ideas_block)

    def _render_startup_block(self, retrieved_startups: Sequence[StartupLike]) -> str:
        if not retrieved_startups:
            return "- No similar startup ideas found."

        lines: List[str] = []
        for idx, item in enumerate(retrieved_startups, start=1):
            lines.append(f"{idx}. {self._describe_startup(item)}")
        return "\n".join(lines)

    def _describe_startup(self, item: StartupLike) -> str:
        if isinstance(item, IdeaSearchResult):
            idea = item.idea
            return f"{idea.title}: {idea.description}"
        if isinstance(item, StartupIdea):
            return f"{item.title}: {item.description}"
        if isinstance(item, dict):
            title = item.get("title", "Untitled idea")
            description = item.get("description", "No description")
            return f"{title}: {description}"
        return str(item)


class ChatLLMClient(Protocol):
    """Protocol for chatbot-style LLM clients."""

    def generate(self, prompt: str) -> str:  # pragma: no cover - interface definition
        ...


class OpenAIChatClient:
    """Client for the OpenAI Chat Completions API."""

    api_url = "https://api.openai.com/v1/chat/completions"

    def __init__(self, api_key: str, model: str = "gpt-4o-mini") -> None:
        if not api_key:
            raise ValueError("OpenAI API key must be provided")
        self.api_key = api_key
        self.model = model

    def generate(self, prompt: str) -> str:
        payload = {
            "model": self.model,
            "messages": [
                {
                    "role": "system",
                    "content": "You are an entrepreneurship advisor who always responds with concise JSON.",
                },
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.6,
        }
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        try:
            response = requests.post(self.api_url, json=payload, headers=headers, timeout=30)
            response.raise_for_status()
        except requests.RequestException as exc:  # pragma: no cover - network boundary
            logger.exception("OpenAI request failed: %s", exc)
            raise RuntimeError("OpenAI request failed") from exc

        data = response.json()
        try:
            return data["choices"][0]["message"]["content"].strip()
        except (KeyError, IndexError) as exc:  # pragma: no cover - defensive programming
            logger.error("Unexpected OpenAI response: %s", data)
            raise RuntimeError("OpenAI response missing completion text") from exc


class GeminiChatClient:
    """Client for the Google Gemini generative language API."""

    api_url_template = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"

    def __init__(self, api_key: str, model: str = "gemini-pro") -> None:
        if not api_key:
            raise ValueError("Gemini API key must be provided")
        self.api_key = api_key
        self.model = model

    def generate(self, prompt: str) -> str:
        params = {"key": self.api_key}
        payload = {
            "contents": [
                {
                    "role": "user",
                    "parts": [{"text": prompt}],
                }
            ]
        }
        url = self.api_url_template.format(model=self.model)
        try:
            response = requests.post(url, params=params, json=payload, timeout=30)
            response.raise_for_status()
        except requests.RequestException as exc:  # pragma: no cover - network boundary
            logger.exception("Gemini request failed: %s", exc)
            raise RuntimeError("Gemini request failed") from exc

        data = response.json()
        try:
            return data["candidates"][0]["content"]["parts"][0]["text"].strip()
        except (KeyError, IndexError) as exc:  # pragma: no cover - defensive programming
            logger.error("Unexpected Gemini response: %s", data)
            raise RuntimeError("Gemini response missing completion text") from exc


class FallbackLLMClient:
    """Deterministic client used when no external provider is configured."""

    def generate(self, prompt: str) -> str:
        # Simple heuristic: echo a structured JSON payload using the provided prompt signal.
        return json.dumps(
            {
                "problem": "Identify the top friction in the highlighted industries.",
                "solution": "Offer an AI-assisted co-founder that tailors roadmaps based on retrieved ideas.",
                "target_market": "Early-stage founders lacking technical depth",
                "revenue_model": "Subscription with milestone-based add-ons",
                "tech_stack": "FastAPI backend, vector search, GPT-powered generation",
            }
        )


def build_llm_client() -> ChatLLMClient:
    """Instantiate the appropriate LLM client based on environment variables."""

    provider = os.getenv("AI_STARTUP_LLM_PROVIDER", "openai").strip().lower()
    if provider == "gemini":
        api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        model = os.getenv("GEMINI_MODEL", "gemini-pro")
        if api_key:
            return GeminiChatClient(api_key=api_key, model=model)
        logger.warning("GEMINI_API_KEY missing; using fallback generator.")
        return FallbackLLMClient()

    api_key = os.getenv("OPENAI_API_KEY")
    model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    if api_key:
        return OpenAIChatClient(api_key=api_key, model=model)
    logger.warning("OPENAI_API_KEY missing; using fallback generator.")
    return FallbackLLMClient()


class StructuredStartupGenerator:
    """Generates structured startup ideas via an LLM."""

    EXPECTED_KEYS = ["problem", "solution", "target_market", "revenue_model", "tech_stack"]

    def __init__(self, llm_client: Optional[ChatLLMClient] = None) -> None:
        self.llm_client = llm_client or build_llm_client()
        self.prompt_builder = PromptBuilder()

    def generate(self, user_profile: str, retrieved_startups: Sequence[StartupLike]) -> Dict[str, str]:
        prompt = self.prompt_builder.build(user_profile, retrieved_startups)
        raw = self.llm_client.generate(prompt)
        return self._parse_response(raw)

    def _parse_response(self, raw: str) -> Dict[str, str]:
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            logger.warning("LLM response was not JSON; returning fallback structure.")
            return self._fallback_dict(raw)

        structured = {key: str(parsed.get(key, "")).strip() for key in self.EXPECTED_KEYS}
        return structured

    def _fallback_dict(self, raw: str) -> Dict[str, str]:
        return {
            "problem": raw.strip(),
            "solution": "",
            "target_market": "",
            "revenue_model": "",
            "tech_stack": "",
        }


class RAGPipeline:
    """Coordinates retrieval, prompt construction, and generation."""

    def __init__(
        self,
        embedding_service: EmbeddingService,
        vector_store: VectorStoreClient,
        default_top_k: int,
        max_recommendations: int,
        structured_generator: Optional[StructuredStartupGenerator] = None,
    ) -> None:
        self.embedding_service = embedding_service
        self.vector_store = vector_store
        self.default_top_k = default_top_k
        self.max_recommendations = max_recommendations
        self.structured_generator = structured_generator or StructuredStartupGenerator()

    def _compose_query(self, request: RecommendationRequest) -> str:
        preference_text = "; ".join(request.preferences) if request.preferences else ""
        components = [request.user_background.strip(), request.problem_statement.strip(), preference_text]
        if request.constraints:
            components.append(request.constraints.strip())
        query = " \n".join(filter(None, components))
        logger.debug("Composed recommendation query: %s", query)
        return query

    def _compose_profile(self, request: RecommendationRequest) -> str:
        preferences = ", ".join(request.preferences) if request.preferences else "None"
        constraints = request.constraints or "None"
        return (
            f"Background: {request.user_background}\n"
            f"Problem: {request.problem_statement}\n"
            f"Preferences: {preferences}\n"
            f"Constraints: {constraints}"
        )

    def _build_structured_recommendations(
        self, context: List[IdeaSearchResult], request: RecommendationRequest
    ) -> List[Recommendation]:
        recommendations: List[Recommendation] = []
        if not context:
            return recommendations

        top_results = context[: self.max_recommendations]
        preference_bonus = 0.1 if request.preferences else 0.0
        preference_set = {pref.lower() for pref in request.preferences}

        for result in top_results:
            overlap = 0.0
            if preference_set:
                overlap = len({tag.lower() for tag in result.idea.tags} & preference_set) / max(
                    len(preference_set), 1
                )
            score = min(1.0, max(0.0, result.score + overlap + preference_bonus))
            rationale = (
                f"Combination of semantic similarity ({result.score:.2f}) and preference alignment ({overlap:.2f}) "
                "indicates strong fit."
            )
            recommendations.append(
                Recommendation(
                    idea=result.idea,
                    rationale=rationale,
                    suitability_score=score,
                )
            )

        return recommendations

    def _format_structured_summary(self, structured: Dict[str, str]) -> str:
        lines = []
        for key in StructuredStartupGenerator.EXPECTED_KEYS:
            value = structured.get(key)
            if value:
                label = key.replace("_", " ").title()
                lines.append(f"{label}: {value}")
        return "\n".join(lines) if lines else "No structured recommendation available."

    def generate_recommendations(self, request: RecommendationRequest) -> RecommendationResponse:
        query = self._compose_query(request)
        embeddings = self.embedding_service.embed_texts([query])
        if not embeddings:
            raise ValueError("Unable to compute embedding for the provided request")

        top_k = request.top_k or self.default_top_k
        search_results = self.vector_store.search_similar_ideas(embeddings[0], top_k)
        structured = self.structured_generator.generate(self._compose_profile(request), search_results)
        summary = self._format_structured_summary(structured)
        recommendations = self._build_structured_recommendations(search_results, request)
        return RecommendationResponse(
            recommendations=recommendations,
            retrieved_context=search_results,
            generator_summary=summary,
            structured_startup=structured,
        )


def generate_structured_startup(
    user_profile: str,
    retrieved_startups: Sequence[StartupLike],
    *,
    generator: Optional[StructuredStartupGenerator] = None,
) -> Dict[str, str]:
    """Convenience function for external callers following the prompt specification."""

    generator = generator or StructuredStartupGenerator()
    return generator.generate(user_profile, retrieved_startups)
