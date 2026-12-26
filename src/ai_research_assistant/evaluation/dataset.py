"""Evaluation question and expected-result models."""

import json
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path


class QuestionCategory(str, Enum):
    """Supported categories for evaluation questions."""

    LOOKUP = "lookup"
    METHOD = "method"
    COMPARISON = "comparison"
    UNANSWERABLE = "unanswerable"


@dataclass(frozen=True, slots=True)
class EvaluationQuestion:
    """A gold question with the evidence and behavior expected from the assistant."""

    question_id: str
    question: str
    category: QuestionCategory | str
    relevant_chunk_ids: tuple[str, ...] = ()
    expected_answer: str | None = None
    should_abstain: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.question_id, str) or not self.question_id.strip():
            raise ValueError("question_id must be a non-empty string")
        if not isinstance(self.question, str) or not self.question.strip():
            raise ValueError("question must be a non-empty string")

        try:
            category = (
                self.category
                if isinstance(self.category, QuestionCategory)
                else QuestionCategory(self.category)
            )
        except (TypeError, ValueError) as error:
            choices = ", ".join(category.value for category in QuestionCategory)
            raise ValueError(f"category must be one of: {choices}") from error
        object.__setattr__(self, "category", category)

        if isinstance(self.relevant_chunk_ids, str):
            raise ValueError(  # noqa: TRY004
                "relevant_chunk_ids must be a sequence of chunk IDs"
            )
        chunk_ids = tuple(self.relevant_chunk_ids)
        if any(
            not isinstance(chunk_id, str) or not chunk_id.strip()
            for chunk_id in chunk_ids
        ):
            raise ValueError("relevant_chunk_ids must contain non-empty strings")
        object.__setattr__(self, "relevant_chunk_ids", chunk_ids)

        if self.expected_answer is not None and (
            not isinstance(self.expected_answer, str)
            or not self.expected_answer.strip()
        ):
            raise ValueError("expected_answer must be a non-empty string or None")
        if not isinstance(self.should_abstain, bool):
            raise ValueError("should_abstain must be a boolean")  # noqa: TRY004
        if self.should_abstain:
            if chunk_ids:
                raise ValueError(
                    "should_abstain questions must not contain relevant_chunk_ids"
                )
            if self.expected_answer is not None:
                raise ValueError(
                    "should_abstain questions must not contain expected_answer"
                )

    def to_dict(self) -> dict[str, object]:
        """Serialize the question to a JSON-compatible dictionary."""
        category = (
            self.category.value
            if isinstance(self.category, QuestionCategory)
            else self.category
        )
        return {
            "question_id": self.question_id,
            "question": self.question,
            "category": category,
            "relevant_chunk_ids": list(self.relevant_chunk_ids),
            "expected_answer": self.expected_answer,
            "should_abstain": self.should_abstain,
        }

    @classmethod
    def from_dict(cls, payload: object) -> EvaluationQuestion:
        """Create a question from an evaluation JSON object."""
        if not isinstance(payload, dict):
            raise ValueError(  # noqa: TRY004
                "Evaluation question must be a JSON object"
            )

        allowed_keys = {
            "question_id",
            "question",
            "category",
            "relevant_chunk_ids",
            "expected_answer",
            "should_abstain",
        }
        unknown_keys = set(payload) - allowed_keys
        if unknown_keys:
            unknown = ", ".join(sorted(unknown_keys))
            raise ValueError(f"Unknown evaluation question fields: {unknown}")

        raw_chunk_ids = payload.get("relevant_chunk_ids", ())
        if not isinstance(raw_chunk_ids, (list, tuple)):
            raise ValueError(  # noqa: TRY004
                "relevant_chunk_ids must be a sequence of chunk IDs"
            )

        return cls(
            question_id=payload.get("question_id"),
            question=payload.get("question"),
            category=payload.get("category"),
            relevant_chunk_ids=tuple(raw_chunk_ids),
            expected_answer=payload.get("expected_answer"),
            should_abstain=payload.get("should_abstain", False),
        )


@dataclass(frozen=True, slots=True)
class EvaluationDataset:
    """A named collection of gold evaluation questions."""

    name: str
    questions: tuple[EvaluationQuestion, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("name must be a non-empty string")

        if isinstance(self.questions, EvaluationQuestion):
            raise ValueError(  # noqa: TRY004
                "questions must be a sequence of EvaluationQuestion objects"
            )
        questions = tuple(
            question
            if isinstance(question, EvaluationQuestion)
            else EvaluationQuestion.from_dict(question)
            for question in self.questions
        )
        ids = [question.question_id for question in questions]
        if len(ids) != len(set(ids)):
            raise ValueError("Evaluation question IDs must be unique")
        object.__setattr__(self, "questions", questions)

    def to_dict(self) -> dict[str, object]:
        """Serialize the dataset to a JSON-compatible dictionary."""
        return {
            "name": self.name,
            "questions": [question.to_dict() for question in self.questions],
        }

    @classmethod
    def from_dict(cls, payload: object) -> EvaluationDataset:
        """Create a dataset from an evaluation JSON object."""
        if not isinstance(payload, dict):
            raise ValueError(  # noqa: TRY004
                "Evaluation dataset must be a JSON object"
            )
        allowed_keys = {"name", "questions"}
        unknown_keys = set(payload) - allowed_keys
        if unknown_keys:
            unknown = ", ".join(sorted(unknown_keys))
            raise ValueError(f"Unknown evaluation dataset fields: {unknown}")
        name = payload.get("name")
        raw_questions = payload.get("questions", [])
        if not isinstance(raw_questions, list):
            raise ValueError("questions must be a JSON array")  # noqa: TRY004
        return cls(name=name, questions=tuple(raw_questions))


def load_evaluation_dataset(path: str | Path) -> EvaluationDataset:
    """Load an evaluation dataset from a JSON file."""
    dataset_path = Path(path)
    try:
        payload = json.loads(dataset_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(
            f"Evaluation dataset contains invalid JSON: {dataset_path}"
        ) from error
    return EvaluationDataset.from_dict(payload)


def save_evaluation_dataset(
    dataset: EvaluationDataset,
    path: str | Path,
) -> None:
    """Write an evaluation dataset to a JSON file."""
    dataset_path = Path(path)
    dataset_path.parent.mkdir(parents=True, exist_ok=True)
    dataset_path.write_text(
        json.dumps(dataset.to_dict(), indent=2) + "\n",
        encoding="utf-8",
    )
