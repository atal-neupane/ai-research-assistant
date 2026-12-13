"""Answer and citation response models."""

import json
from dataclasses import dataclass, field
from typing import ClassVar

from ai_research_assistant.generation.llm import LanguageModel
from ai_research_assistant.generation.prompts import (
    SYSTEM_PROMPT,
    build_user_prompt,
)
from ai_research_assistant.ingestion.models import Chunk
from ai_research_assistant.retrieval.search import HybridSearchResult


@dataclass(frozen=True, slots=True)
class Citation:
    """A passage cited by a generated answer."""

    paper_id: str
    title: str
    section: str
    source_id: str
    chunk_id: str
    quote: str


@dataclass(frozen=True, slots=True)
class Answer:
    """A grounded answer returned by the assistant."""

    answer: str
    citations: list[Citation] = field(default_factory=list)
    confidence: str = "low"
    abstained: bool = True


class AnswerGenerationError(RuntimeError):
    """Raised when the model response cannot form a grounded answer."""


class GroundedAnswerGenerator:
    """Generate answers and validate citations against retrieved passages."""

    _CONFIDENCE_LEVELS: ClassVar[set[str]] = {"high", "medium", "low"}
    _ABSTENTION = "I don't have enough evidence in the retrieved papers to answer that."

    def __init__(self, language_model: LanguageModel) -> None:
        self.language_model = language_model

    def generate(
        self,
        query: str,
        results: list[HybridSearchResult],
    ) -> Answer:
        """Generate a cited answer, abstaining when no passages were retrieved."""
        if not query.strip():
            raise ValueError("Query must not be empty")
        if not results:
            return Answer(answer=self._ABSTENTION)

        response = self.language_model.generate(
            SYSTEM_PROMPT,
            build_user_prompt(query, results),
        )
        payload = self._parse_response(response)
        return self._validate_answer(payload, results)

    def _parse_response(self, response: str) -> dict[str, object]:
        try:
            payload = json.loads(response)
        except json.JSONDecodeError as error:
            raise AnswerGenerationError(
                "Language model returned invalid JSON"
            ) from error
        if not isinstance(payload, dict):
            raise AnswerGenerationError("Language model response must be a JSON object")
        return payload

    def _validate_answer(
        self,
        payload: dict[str, object],
        results: list[HybridSearchResult],
    ) -> Answer:
        answer_text = payload.get("answer")
        confidence = payload.get("confidence")
        abstained = payload.get("abstained")
        raw_citations = payload.get("citations")

        if not isinstance(answer_text, str) or not answer_text.strip():
            raise AnswerGenerationError("Answer must be a non-empty string")
        if not isinstance(confidence, str) or confidence not in self._CONFIDENCE_LEVELS:
            raise AnswerGenerationError("Confidence must be high, medium, or low")
        if not isinstance(abstained, bool):
            raise AnswerGenerationError("abstained must be a boolean")
        if not isinstance(raw_citations, list):
            raise AnswerGenerationError("citations must be a list")

        chunks: dict[str, Chunk] = {
            f"P{index}": result.chunk for index, result in enumerate(results, start=1)
        }
        citations = [
            self._validate_citation(citation, chunks) for citation in raw_citations
        ]
        if not abstained and not citations:
            raise AnswerGenerationError(
                "A non-abstained answer must include at least one valid citation"
            )

        return Answer(
            answer=answer_text.strip(),
            citations=citations,
            confidence=confidence,
            abstained=abstained,
        )

    def _validate_citation(
        self,
        raw_citation: object,
        chunks: dict[str, Chunk],
    ) -> Citation:
        if not isinstance(raw_citation, dict):
            raise AnswerGenerationError("Each citation must be a JSON object")
        source_id = raw_citation.get("source_id")
        quote = raw_citation.get("quote")
        if not isinstance(source_id, str) or not isinstance(quote, str) or not quote:
            raise AnswerGenerationError(
                "Each citation requires a source_id and a non-empty quote"
            )
        chunk = chunks.get(source_id)
        if chunk is None:
            raise AnswerGenerationError("Citation references an unknown source_id")
        if quote not in chunk.text:
            raise AnswerGenerationError(
                "Citation quote is not an exact substring of its retrieved passage"
            )
        return Citation(
            paper_id=chunk.paper_id,
            title=chunk.title,
            section=chunk.section,
            source_id=source_id,
            chunk_id=chunk.chunk_id,
            quote=quote,
        )
