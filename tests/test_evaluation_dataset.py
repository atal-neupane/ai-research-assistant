import json

import pytest

from ai_research_assistant.evaluation import (
    EvaluationDataset,
    EvaluationQuestion,
    QuestionCategory,
    load_evaluation_dataset,
    save_evaluation_dataset,
)


def test_evaluation_question_normalizes_category_and_chunk_ids():
    question = EvaluationQuestion(
        question_id="lookup-1",
        question="Which papers report FPS?",
        category="lookup",
        relevant_chunk_ids=["paper-1:s1:c1", "paper-2:s3:c2"],
    )

    assert question.category == QuestionCategory.LOOKUP
    assert question.relevant_chunk_ids == (
        "paper-1:s1:c1",
        "paper-2:s3:c2",
    )


def test_evaluation_dataset_round_trips_through_json(tmp_path):
    dataset = EvaluationDataset(
        name="3DGS compression baseline",
        questions=(
            EvaluationQuestion(
                question_id="comparison-1",
                question="Compare two pruning methods.",
                category=QuestionCategory.COMPARISON,
                relevant_chunk_ids=("paper-1:s4:c1",),
                expected_answer="One method prunes earlier.",
            ),
            EvaluationQuestion(
                question_id="unanswerable-1",
                question="Which paper invented holographic Gaussian halos?",
                category=QuestionCategory.UNANSWERABLE,
                should_abstain=True,
            ),
        ),
    )
    path = tmp_path / "eval" / "questions.json"

    save_evaluation_dataset(dataset, path)
    loaded = load_evaluation_dataset(path)

    assert loaded == dataset
    assert json.loads(path.read_text()) == dataset.to_dict()


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        (
            {"question_id": "", "question": "Question", "category": "lookup"},
            "question_id",
        ),
        ({"question_id": "q1", "question": "", "category": "lookup"}, "question"),
        (
            {"question_id": "q1", "question": "Question", "category": "unknown"},
            "category",
        ),
        (
            {
                "question_id": "q1",
                "question": "Question",
                "category": "lookup",
                "relevant_chunk_ids": "chunk-1",
            },
            "sequence",
        ),
        (
            {
                "question_id": "q1",
                "question": "Question",
                "category": "unanswerable",
                "should_abstain": True,
                "relevant_chunk_ids": ["chunk-1"],
            },
            "must not contain relevant_chunk_ids",
        ),
    ],
)
def test_evaluation_question_rejects_invalid_payload(payload, message):
    with pytest.raises(ValueError, match=message):
        EvaluationQuestion.from_dict(payload)


def test_evaluation_dataset_rejects_duplicate_ids():
    question = EvaluationQuestion(
        question_id="q1",
        question="Question",
        category="lookup",
    )

    with pytest.raises(ValueError, match="IDs must be unique"):
        EvaluationDataset(name="test", questions=(question, question))


def test_evaluation_dataset_rejects_unknown_json_fields(tmp_path):
    path = tmp_path / "dataset.json"
    path.write_text(
        json.dumps(
            {
                "name": "test",
                "questions": [],
                "unexpected": True,
            }
        )
    )

    with pytest.raises(ValueError, match="Unknown evaluation dataset fields"):
        load_evaluation_dataset(path)
