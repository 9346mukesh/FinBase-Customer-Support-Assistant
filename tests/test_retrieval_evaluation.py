
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from app.evaluation import evaluate as evaluation


def make_question(**overrides):
    """Build a valid answerable retrieval evaluation question."""
    question = {
        "id": "TEST-001",
        "question": "What is the minimum fixed deposit amount?",
        "expected_references": [
            {
                "source": "sample_1.pdf",
                "pages": [1],
            }
        ],
        "expected_facts": ["₹1,000"],
        "should_abstain": False,
    }
    question.update(overrides)
    return question


def make_chunk(
    source="sample_1.pdf",
    page=1,
    content="The minimum fixed deposit amount is ₹1,000.",
):
    """Build a lightweight retrieved chunk."""
    return SimpleNamespace(
        source=source,
        page=page,
        content=content,
    )


def write_dataset(tmp_path, monkeypatch, questions, total=None):
    """Write a valid dataset and point the evaluator to it."""
    dataset = {
        "dataset_name": "Test dataset",
        "version": "1.0",
        "description": "Retrieval evaluator tests",
        "total_questions": (
            len(questions) if total is None else total
        ),
        "test_cases": questions,
    }

    file_path = tmp_path / "questions.json"
    file_path.write_text(json.dumps(dataset), encoding="utf-8")
    monkeypatch.setattr(evaluation, "EVALUATION_FILE", file_path)

    return file_path


# ---------------------------------------------------------------------
# Dataset loading and validation
# ---------------------------------------------------------------------

def test_load_test_questions_successfully(tmp_path, monkeypatch):
    questions = [make_question()]
    write_dataset(tmp_path, monkeypatch, questions)

    assert evaluation.load_test_questions() == questions


def test_load_test_questions_file_not_found(tmp_path, monkeypatch):
    file_path = tmp_path / "missing.json"
    monkeypatch.setattr(evaluation, "EVALUATION_FILE", file_path)

    with pytest.raises(FileNotFoundError):
        evaluation.load_test_questions()


def test_load_test_questions_invalid_json(tmp_path, monkeypatch):
    file_path = tmp_path / "questions.json"
    file_path.write_text("{invalid json", encoding="utf-8")
    monkeypatch.setattr(evaluation, "EVALUATION_FILE", file_path)

    with pytest.raises(json.JSONDecodeError):
        evaluation.load_test_questions()


@pytest.mark.parametrize("content", ["[]", "null", '"text"'])
def test_load_test_questions_rejects_non_object_dataset(
    tmp_path,
    monkeypatch,
    content,
):
    file_path = tmp_path / "questions.json"
    file_path.write_text(content, encoding="utf-8")
    monkeypatch.setattr(evaluation, "EVALUATION_FILE", file_path)

    with pytest.raises(ValueError, match="JSON object"):
        evaluation.load_test_questions()


@pytest.mark.parametrize("test_cases", [None, [], "invalid"])
def test_load_test_questions_rejects_invalid_test_cases(
    tmp_path,
    monkeypatch,
    test_cases,
):
    dataset = {
        "total_questions": 0,
        "test_cases": test_cases,
    }
    file_path = tmp_path / "questions.json"
    file_path.write_text(json.dumps(dataset), encoding="utf-8")
    monkeypatch.setattr(evaluation, "EVALUATION_FILE", file_path)

    with pytest.raises(ValueError, match="test_cases"):
        evaluation.load_test_questions()


def test_load_test_questions_rejects_incorrect_declared_total(
    tmp_path,
    monkeypatch,
):
    write_dataset(
        tmp_path,
        monkeypatch,
        [make_question()],
        total=2,
    )

    with pytest.raises(ValueError, match="declares"):
        evaluation.load_test_questions()


def test_load_test_questions_rejects_duplicate_ids(
    tmp_path,
    monkeypatch,
):
    questions = [
        make_question(),
        make_question(question="Another question"),
    ]
    write_dataset(tmp_path, monkeypatch, questions)

    with pytest.raises(ValueError, match="Duplicate question ID"):
        evaluation.load_test_questions()


@pytest.mark.parametrize(
    "overrides",
    [
        {"id": ""},
        {"id": 123},
        {"question": ""},
        {"question": " "},
        {"expected_references": "invalid"},
        {"expected_facts": "invalid"},
        {"should_abstain": "false"},
    ],
)
def test_load_test_questions_rejects_invalid_fields(
    tmp_path,
    monkeypatch,
    overrides,
):
    write_dataset(
        tmp_path,
        monkeypatch,
        [make_question(**overrides)],
    )

    with pytest.raises(ValueError):
        evaluation.load_test_questions()


def test_load_test_questions_requires_reference_for_answerable_question(
    tmp_path,
    monkeypatch,
):
    question = make_question(expected_references=[])
    write_dataset(tmp_path, monkeypatch, [question])

    with pytest.raises(ValueError, match="at least one expected reference"):
        evaluation.load_test_questions()


def test_load_test_questions_accepts_abstention_without_references(
    tmp_path,
    monkeypatch,
):
    question = make_question(
        expected_references=[],
        should_abstain=True,
    )
    write_dataset(tmp_path, monkeypatch, [question])

    assert evaluation.load_test_questions() == [question]


# ---------------------------------------------------------------------
# Reference validation
# ---------------------------------------------------------------------

def test_validate_reference_successfully():
    result = evaluation.validate_reference(
        {
            "source": "sample_1.pdf",
            "pages": [1, 2],
            "match_type": "any",
        },
        "TEST-001",
    )

    assert result == ("sample_1.pdf", [1, 2], "any")


@pytest.mark.parametrize(
    "reference",
    [
        "invalid",
        {},
        {"source": "", "pages": [1]},
        {"source": "sample.pdf", "pages": []},
        {"source": "sample.pdf", "pages": "1"},
        {"source": "sample.pdf", "pages": [0]},
        {"source": "sample.pdf", "pages": [-1]},
        {"source": "sample.pdf", "pages": [True]},
        {"source": "sample.pdf", "pages": [1.5]},
        {"source": "sample.pdf", "pages": [1, 1]},
        {
            "source": "sample.pdf",
            "pages": [1],
            "match_type": "invalid",
        },
    ],
)
def test_validate_reference_rejects_invalid_reference(reference):
    with pytest.raises(ValueError):
        evaluation.validate_reference(reference, "TEST-001")


# ---------------------------------------------------------------------
# Source and page normalization
# ---------------------------------------------------------------------

def test_normalize_source_returns_lowercase_filename():
    assert evaluation.normalize_source(
        "documents/Sample_1.PDF"
    ) == "sample_1.pdf"


@pytest.mark.parametrize(
    "page, expected",
    [
        (1, 1),
        ("2", 2),
        (0, None),
        (-1, None),
        (True, None),
        ("invalid", None),
        (None, None),
    ],
)
def test_normalize_page(page, expected):
    assert evaluation.normalize_page(page) == expected


def test_get_expected_reference_groups_all_pages():
    question = make_question(
        expected_references=[
            {
                "source": "sample_1.pdf",
                "pages": [1, 2],
            }
        ]
    )

    groups = evaluation.get_expected_reference_groups(question)

    assert groups == [
        frozenset({("sample_1.pdf", 1)}),
        frozenset({("sample_1.pdf", 2)}),
    ]


def test_get_expected_reference_groups_any_pages():
    question = make_question(
        expected_references=[
            {
                "source": "sample_1.pdf",
                "pages": [1, 2],
                "match_type": "any",
            }
        ]
    )

    groups = evaluation.get_expected_reference_groups(question)

    assert groups == [
        frozenset({
            ("sample_1.pdf", 1),
            ("sample_1.pdf", 2),
        })
    ]


def test_get_expected_source_pages_returns_union():
    question = make_question(
        expected_references=[
            {"source": "sample_1.pdf", "pages": [1, 2]},
            {"source": "sample_2.pdf", "pages": [3]},
        ]
    )

    assert evaluation.get_expected_source_pages(question) == {
        ("sample_1.pdf", 1),
        ("sample_1.pdf", 2),
        ("sample_2.pdf", 3),
    }


def test_get_retrieved_source_pages_deduplicates_preserving_order():
    results = [
        make_chunk(page=2),
        make_chunk(page=1),
        make_chunk(page=2),
        make_chunk(source="sample_2.pdf", page=3),
        make_chunk(page=0),
    ]

    assert evaluation.get_retrieved_source_pages(results) == [
        ("sample_1.pdf", 2),
        ("sample_1.pdf", 1),
        ("sample_2.pdf", 3),
    ]


# ---------------------------------------------------------------------
# Ranking and metric calculations
# ---------------------------------------------------------------------

def test_find_first_relevant_rank_returns_original_chunk_rank():
    results = [
        make_chunk(page=9),
        make_chunk(page=9),
        make_chunk(page=1),
    ]

    rank = evaluation.find_first_relevant_rank(
        results,
        {("sample_1.pdf", 1)},
    )

    assert rank == 3


def test_find_first_relevant_rank_returns_none():
    results = [make_chunk(page=9)]

    assert evaluation.find_first_relevant_rank(
        results,
        {("sample_1.pdf", 1)},
    ) is None


def test_calculate_page_precision():
    retrieved = [
        ("sample_1.pdf", 1),
        ("sample_1.pdf", 2),
        ("sample_2.pdf", 3),
    ]
    expected = {
        ("sample_1.pdf", 1),
        ("sample_1.pdf", 2),
    }

    assert evaluation.calculate_page_precision(
        retrieved,
        expected,
    ) == pytest.approx(2 / 3)


def test_calculate_page_precision_returns_zero_for_no_pages():
    assert evaluation.calculate_page_precision(
        [],
        {("sample_1.pdf", 1)},
    ) == 0.0


def test_calculate_group_recall_all_requirements_satisfied():
    retrieved = [
        ("sample_1.pdf", 1),
        ("sample_1.pdf", 2),
    ]
    groups = [
        frozenset({("sample_1.pdf", 1)}),
        frozenset({("sample_1.pdf", 2)}),
    ]

    assert evaluation.calculate_group_recall(
        retrieved,
        groups,
    ) == 1.0


def test_calculate_group_recall_any_page_satisfies_group():
    retrieved = [("sample_1.pdf", 2)]
    groups = [
        frozenset({
            ("sample_1.pdf", 1),
            ("sample_1.pdf", 2),
        })
    ]

    assert evaluation.calculate_group_recall(
        retrieved,
        groups,
    ) == 1.0


def test_calculate_group_recall_returns_partial_recall():
    retrieved = [("sample_1.pdf", 1)]
    groups = [
        frozenset({("sample_1.pdf", 1)}),
        frozenset({("sample_1.pdf", 2)}),
    ]

    assert evaluation.calculate_group_recall(
        retrieved,
        groups,
    ) == 0.5


def test_calculate_group_recall_returns_zero_for_no_groups():
    assert evaluation.calculate_group_recall([], []) == 0.0


def test_calculate_query_metrics():
    question = make_question()
    results = [
        make_chunk(page=9),
        make_chunk(page=1),
        make_chunk(page=1),
    ]

    result = evaluation.calculate_query_metrics(question, results)

    assert result.question_id == "TEST-001"
    assert result.retrieved_count == 3
    assert result.first_relevant_rank == 2
    assert result.hit_at_1 == 0
    assert result.hit_at_3 == 1
    assert result.hit_at_5 == 1
    assert result.page_precision_at_5 == pytest.approx(0.5)
    assert result.recall_at_5 == 1.0
    assert result.reciprocal_rank == pytest.approx(0.5)
    assert result.retrieved_pages == (
        ("sample_1.pdf", 9),
        ("sample_1.pdf", 1),
    )


def test_calculate_aggregate_metrics():
    first = evaluation.calculate_query_metrics(
        make_question(),
        [make_chunk(page=1)],
    )
    second = evaluation.calculate_query_metrics(
        make_question(id="TEST-002"),
        [make_chunk(page=9)],
    )

    metrics = evaluation.calculate_aggregate_metrics(
        [first, second]
    )

    assert metrics["hit@1"] == 0.5
    assert metrics["hit@3"] == 0.5
    assert metrics["hit@5"] == 0.5
    assert metrics["page_precision@5"] == 0.5
    assert metrics["recall@5"] == 0.5
    assert metrics["mrr"] == 0.5


def test_calculate_aggregate_metrics_returns_zeros_for_empty_input():
    assert evaluation.calculate_aggregate_metrics([]) == {
        "hit@1": 0.0,
        "hit@3": 0.0,
        "hit@5": 0.0,
        "page_precision@5": 0.0,
        "chunk_precision@5": 0.0,
        "recall@5": 0.0,
        "mrr": 0.0,
    }


# ---------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------

def test_print_query_results(capsys):
    result = evaluation.calculate_query_metrics(
        make_question(),
        [make_chunk()],
    )

    evaluation.print_query_results(result)
    output = capsys.readouterr().out

    assert "TEST-001" in output
    assert "First relevant rank: 1" in output
    assert "sample_1.pdf, page 1 (Relevant)" in output


def test_print_summary(capsys):
    evaluation.print_summary(
        metrics={
            "hit@1": 1.0,
            "hit@3": 1.0,
            "hit@5": 1.0,
            "page_precision@5": 0.5,
            "recall@5": 1.0,
            "mrr": 1.0,
        },
        evaluated_count=29,
        abstention_count=5,
    )

    output = capsys.readouterr().out

    assert "RETRIEVAL EVALUATION SUMMARY" in output
    assert "Answerable questions evaluated: 29" in output
    assert "Abstention questions excluded: 5" in output
    assert "HIT@1" in output
    assert "PagePrecision@5" in output


# ---------------------------------------------------------------------
# Evaluation execution
# ---------------------------------------------------------------------

def test_run_evaluation_skips_abstention_questions(
    monkeypatch,
    capsys,
):
    questions = [
        make_question(),
        make_question(
            id="TEST-002",
            should_abstain=True,
            expected_references=[],
        ),
    ]

    retriever = Mock()
    retriever.retrieve.return_value = [make_chunk()]

    monkeypatch.setattr(
        evaluation,
        "load_test_questions",
        lambda: questions,
    )
    monkeypatch.setattr(
        evaluation,
        "get_retriever",
        lambda: retriever,
    )

    evaluation.run_evaluation()

    retriever.retrieve.assert_called_once_with(
        query=questions[0]["question"],
        top_k=evaluation.TOP_K,
    )

    output = capsys.readouterr().out
    assert "Answerable questions evaluated: 1" in output
    assert "Abstention questions excluded: 1" in output
    assert "TEST-002" in output


def test_run_evaluation_fails_when_no_answerable_questions(
    monkeypatch,
):
    questions = [
        make_question(
            should_abstain=True,
            expected_references=[],
        )
    ]

    monkeypatch.setattr(
        evaluation,
        "load_test_questions",
        lambda: questions,
    )
    monkeypatch.setattr(
        evaluation,
        "get_retriever",
        lambda: Mock(),
    )

    with pytest.raises(
        RuntimeError,
        match="No answerable questions",
    ):
        evaluation.run_evaluation()
