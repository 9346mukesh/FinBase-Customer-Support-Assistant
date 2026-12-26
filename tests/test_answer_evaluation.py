
"""Unit tests for the answer-quality evaluation framework."""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from app.evaluation import evaluate_answers as evaluation


def make_test_case(**overrides):
    """Create a valid answer evaluation test case."""

    test_case = {
        "id": "ANS-001",
        "query": "What is the processing fee?",
        "expected_outcome": "SUPPORTED",
        "expected_answer_facts": ["processing fee is 2%"],
        "expected_references": [
            {"source": "fees.pdf", "page": 3}
        ],
        "expected_abstained": False,
    }

    test_case.update(overrides)
    return test_case


def make_source(source="fees.pdf", page=3):
    """Create a mock retrieved source reference."""

    return SimpleNamespace(source=source, page=page)


def make_llm_result(
    answer="The processing fee is 2%.",
    sources=None,
    abstained=False,
):
    """Create a mock LLM answer result."""

    return SimpleNamespace(
        answer=answer,
        sources=sources if sources is not None else [
            make_source()
        ],
        abstained=abstained,
    )


# ---------------------------------------------------------------------
# load_json_file
# ---------------------------------------------------------------------


def test_load_json_file_successfully(tmp_path):
    file_path = tmp_path / "data.json"
    expected_data = [{"id": "ANS-001"}]

    file_path.write_text(
        json.dumps(expected_data),
        encoding="utf-8",
    )

    assert evaluation.load_json_file(file_path) == expected_data


def test_load_json_file_not_found(tmp_path):
    file_path = tmp_path / "missing.json"

    with pytest.raises(FileNotFoundError, match="Evaluation dataset not found"):
        evaluation.load_json_file(file_path)


def test_load_json_file_invalid_json(tmp_path):
    file_path = tmp_path / "invalid.json"
    file_path.write_text("{invalid json", encoding="utf-8")

    with pytest.raises(ValueError, match="Invalid JSON"):
        evaluation.load_json_file(file_path)


@pytest.mark.parametrize(
    "content",
    [
        "{}",
        '"invalid"',
        "null",
        "123",
    ],
)
def test_load_json_file_rejects_non_list_data(tmp_path, content):
    file_path = tmp_path / "data.json"
    file_path.write_text(content, encoding="utf-8")

    with pytest.raises(ValueError, match="Expected a JSON list"):
        evaluation.load_json_file(file_path)


def test_load_json_file_accepts_empty_list(tmp_path):
    file_path = tmp_path / "data.json"
    file_path.write_text("[]", encoding="utf-8")

    assert evaluation.load_json_file(file_path) == []


# ---------------------------------------------------------------------
# load_test_cases
# ---------------------------------------------------------------------


def patch_evaluation_files(monkeypatch, questions, answers):
    """Replace evaluation dataset paths with temporary JSON files."""

    questions_file = Path("/tmp/test_questions.json")
    answers_file = Path("/tmp/test_answers.json")

    monkeypatch.setattr(evaluation, "QUESTIONS_FILE", questions_file)
    monkeypatch.setattr(evaluation, "ANSWERS_FILE", answers_file)

    monkeypatch.setattr(
        evaluation,
        "load_json_file",
        lambda path: questions if path == questions_file else answers,
    )


def test_load_test_cases_successfully(monkeypatch):
    question = {
        "id": "ANS-001",
        "query": "What is the processing fee?",
        "expected_outcome": "SUPPORTED",
    }

    answer = {
        "id": "ANS-001",
        "expected_outcome": "SUPPORTED",
        "expected_answer_facts": ["processing fee is 2%"],
        "expected_references": [{"source": "fees.pdf", "page": 3}],
        "expected_abstained": False,
    }

    patch_evaluation_files(monkeypatch, [question], [answer])

    result = evaluation.load_test_cases()

    assert len(result) == 1
    assert result[0]["id"] == "ANS-001"
    assert result[0]["query"] == question["query"]
    assert result[0]["expected_answer_facts"] == answer["expected_answer_facts"]


def test_load_test_cases_rejects_invalid_question(monkeypatch):
    question = {
        "id": "ANS-001",
        "query": " ",
        "expected_outcome": "SUPPORTED",
    }

    patch_evaluation_files(monkeypatch, [question], [])

    with pytest.raises(ValueError, match="valid id and non-empty query"):
        evaluation.load_test_cases()


def test_load_test_cases_rejects_missing_question_id(monkeypatch):
    question = {
        "query": "What is the processing fee?",
        "expected_outcome": "SUPPORTED",
    }

    patch_evaluation_files(monkeypatch, [question], [])

    with pytest.raises(ValueError, match="valid id and non-empty query"):
        evaluation.load_test_cases()


def test_load_test_cases_rejects_duplicate_question_ids(monkeypatch):
    question = {
        "id": "ANS-001",
        "query": "What is the processing fee?",
        "expected_outcome": "SUPPORTED",
    }

    patch_evaluation_files(
        monkeypatch,
        [question, question.copy()],
        [],
    )

    with pytest.raises(ValueError, match="Duplicate question ID"):
        evaluation.load_test_cases()


def test_load_test_cases_rejects_missing_answer_id(monkeypatch):
    question = {
        "id": "ANS-001",
        "query": "What is the processing fee?",
        "expected_outcome": "SUPPORTED",
    }

    patch_evaluation_files(monkeypatch, [question], [{}])

    with pytest.raises(ValueError, match="answer expectation must contain an id"):
        evaluation.load_test_cases()


def test_load_test_cases_rejects_duplicate_answer_ids(monkeypatch):
    question = {
        "id": "ANS-001",
        "query": "What is the processing fee?",
        "expected_outcome": "SUPPORTED",
    }

    answer = make_test_case()

    patch_evaluation_files(
        monkeypatch,
        [question],
        [answer, answer.copy()],
    )

    with pytest.raises(ValueError, match="Duplicate answer expectation ID"):
        evaluation.load_test_cases()


def test_load_test_cases_rejects_unmatched_answer_id(monkeypatch):
    question = {
        "id": "ANS-001",
        "query": "What is the processing fee?",
        "expected_outcome": "SUPPORTED",
    }

    answer = make_test_case(id="ANS-002")

    patch_evaluation_files(monkeypatch, [question], [answer])

    with pytest.raises(ValueError, match="No matching question found"):
        evaluation.load_test_cases()


def test_load_test_cases_rejects_outcome_mismatch(monkeypatch):
    question = {
        "id": "ANS-001",
        "query": "What is the processing fee?",
        "expected_outcome": "SUPPORTED",
    }

    answer = make_test_case(expected_outcome="NOT_FOUND")

    patch_evaluation_files(monkeypatch, [question], [answer])

    with pytest.raises(ValueError, match="Expected outcome mismatch"):
        evaluation.load_test_cases()


@pytest.mark.parametrize(
    "field",
    [
        "expected_answer_facts",
        "expected_references",
        "expected_abstained",
    ],
)
def test_load_test_cases_rejects_missing_answer_fields(monkeypatch, field):
    question = {
        "id": "ANS-001",
        "query": "What is the processing fee?",
        "expected_outcome": "SUPPORTED",
    }

    answer = make_test_case()
    del answer[field]

    patch_evaluation_files(monkeypatch, [question], [answer])

    with pytest.raises(ValueError, match="Missing field"):
        evaluation.load_test_cases()


@pytest.mark.parametrize(
    ("field", "invalid_value", "error_message"),
    [
        (
            "expected_answer_facts",
            "processing fee is 2%",
            "expected_answer_facts must be a list",
        ),
        (
            "expected_references",
            "fees.pdf",
            "expected_references must be a list",
        ),
        (
            "expected_abstained",
            "false",
            "expected_abstained must be a boolean",
        ),
    ],
)
def test_load_test_cases_rejects_invalid_field_types(
    monkeypatch,
    field,
    invalid_value,
    error_message,
):
    question = {
        "id": "ANS-001",
        "query": "What is the processing fee?",
        "expected_outcome": "SUPPORTED",
    }

    answer = make_test_case(**{field: invalid_value})

    patch_evaluation_files(monkeypatch, [question], [answer])

    with pytest.raises(ValueError, match=error_message):
        evaluation.load_test_cases()


def test_load_test_cases_rejects_missing_answer_expectations(monkeypatch):
    question = {
        "id": "ANS-001",
        "query": "What is the processing fee?",
        "expected_outcome": "SUPPORTED",
    }

    patch_evaluation_files(monkeypatch, [question], [])

    with pytest.raises(ValueError, match="missing test IDs"):
        evaluation.load_test_cases()


# ---------------------------------------------------------------------
# normalize_text and check_answer_facts
# ---------------------------------------------------------------------


def test_normalize_text_case_and_whitespace():
    result = evaluation.normalize_text("  Processing   FEE  IS 2%  ")

    assert result == "processing fee is 2%"


def test_normalize_text_normalizes_rupee_amount():
    result = evaluation.normalize_text("The fee is ₹ 5,000.")

    assert result == "the fee is ₹5,000."


def test_normalize_text_removes_markdown():
    result = evaluation.normalize_text("**Processing** _fee_ `is 2%`")

    assert result == "processing fee is 2%"


def test_normalize_text_normalizes_percentage_spacing():
    result = evaluation.normalize_text("Interest rate is  12 %")

    assert result == "interest rate is 12%"


def test_check_answer_facts_all_present():
    answer = "The processing fee is 2% and the loan term is 12 months."

    facts = [
        "processing fee is 2%",
        "loan term is 12 months",
    ]

    assert evaluation.check_answer_facts(answer, facts) == (2, 2)


def test_check_answer_facts_partially_present():
    answer = "The processing fee is 2%."

    facts = [
        "processing fee is 2%",
        "loan term is 12 months",
    ]

    assert evaluation.check_answer_facts(answer, facts) == (1, 2)


def test_check_answer_facts_none_present():
    answer = "Please contact customer support."

    facts = ["processing fee is 2%"]

    assert evaluation.check_answer_facts(answer, facts) == (0, 1)


def test_check_answer_facts_empty_expectations():
    assert evaluation.check_answer_facts("Any answer", []) == (0, 0)


# ---------------------------------------------------------------------
# normalize_reference and evaluate_citations
# ---------------------------------------------------------------------


def test_normalize_reference_uses_filename_and_casefold():
    result = evaluation.normalize_reference(
        "documents/Policies/FEES.PDF",
        3,
    )

    assert result == ("fees.pdf", 3)


def test_normalize_reference_supports_missing_page():
    assert evaluation.normalize_reference("fees.pdf", None) == (
        "fees.pdf",
        None,
    )


def test_evaluate_citations_all_references_correct():
    actual = [
        make_source("fees.pdf", 3),
        make_source("charges.pdf", 5),
    ]

    expected = [
        {"source": "fees.pdf", "page": 3},
        {"source": "charges.pdf", "page": 5},
    ]

    precision, coverage = evaluation.evaluate_citations(actual, expected)

    assert precision == 1.0
    assert coverage is True


def test_evaluate_citations_rejects_unexpected_reference():
    actual = [
        make_source("fees.pdf", 3),
        make_source("unrelated.pdf", 8),
    ]

    expected = [
        {"source": "fees.pdf", "page": 3},
    ]

    precision, coverage = evaluation.evaluate_citations(actual, expected)

    assert precision == 0.5
    assert coverage is True


def test_evaluate_citations_rejects_wrong_page():
    actual = [make_source("fees.pdf", 4)]
    expected = [{"source": "fees.pdf", "page": 3}]

    precision, coverage = evaluation.evaluate_citations(actual, expected)

    assert precision == 0.0
    assert coverage is False


def test_evaluate_citations_rejects_wrong_source():
    actual = [make_source("other.pdf", 3)]
    expected = [{"source": "fees.pdf", "page": 3}]

    precision, coverage = evaluation.evaluate_citations(actual, expected)

    assert precision == 0.0
    assert coverage is False


def test_evaluate_citations_with_no_actual_references():
    precision, coverage = evaluation.evaluate_citations(
        [],
        [{"source": "fees.pdf", "page": 3}],
    )

    assert precision == 0.0
    assert coverage is False


def test_evaluate_citations_with_no_expected_references():
    precision, coverage = evaluation.evaluate_citations(
        [],
        [],
    )

    assert precision == 1.0
    assert coverage is True


def test_evaluate_citations_rejects_actual_when_none_expected():
    precision, coverage = evaluation.evaluate_citations(
        [make_source()],
        [],
    )

    assert precision == 0.0
    assert coverage is False


def test_evaluate_citations_deduplicates_references():
    actual = [
        make_source("fees.pdf", 3),
        make_source("fees.pdf", 3),
    ]

    expected = [{"source": "fees.pdf", "page": 3}]

    precision, coverage = evaluation.evaluate_citations(actual, expected)

    assert precision == 1.0
    assert coverage is True


# ---------------------------------------------------------------------
# evaluate_test_case
# ---------------------------------------------------------------------


def test_evaluate_test_case_passes_with_correct_answer():
    test_case = make_test_case()

    retriever = Mock()
    retriever.retrieve.return_value = ["retrieved chunk"]

    llm_service = Mock()
    llm_service.generate_answer.return_value = make_llm_result()

    result = evaluation.evaluate_test_case(
        test_case,
        retriever,
        llm_service,
    )

    assert result.status == "PASS"
    assert result.passed is True
    assert result.facts_passed == 1
    assert result.facts_total == 1
    assert result.citation_precision == 1.0
    assert result.citation_coverage is True
    assert result.abstention_correct is True

    retriever.retrieve.assert_called_once_with(
        query=test_case["query"],
        top_k=evaluation.TOP_K,
    )

    llm_service.generate_answer.assert_called_once_with(
        question=test_case["query"],
        retrieved_chunks=["retrieved chunk"],
    )


def test_evaluate_test_case_fails_when_fact_is_missing():
    test_case = make_test_case()

    retriever = Mock()
    retriever.retrieve.return_value = []

    llm_service = Mock()
    llm_service.generate_answer.return_value = make_llm_result(
        answer="Please contact customer support."
    )

    result = evaluation.evaluate_test_case(
        test_case,
        retriever,
        llm_service,
    )

    assert result.status == "FAIL"
    assert result.passed is False
    assert result.facts_passed == 0


def test_evaluate_test_case_fails_when_citation_is_wrong():
    test_case = make_test_case()

    retriever = Mock()
    retriever.retrieve.return_value = []

    llm_service = Mock()
    llm_service.generate_answer.return_value = make_llm_result(
        sources=[make_source("other.pdf", 8)]
    )

    result = evaluation.evaluate_test_case(
        test_case,
        retriever,
        llm_service,
    )

    assert result.status == "FAIL"
    assert result.citation_precision == 0.0
    assert result.citation_coverage is False


def test_evaluate_test_case_fails_when_abstention_is_incorrect():
    test_case = make_test_case(expected_abstained=True)

    retriever = Mock()
    retriever.retrieve.return_value = []

    llm_service = Mock()
    llm_service.generate_answer.return_value = make_llm_result(
        answer="The processing fee is 2%.",
        abstained=False,
    )

    result = evaluation.evaluate_test_case(
        test_case,
        retriever,
        llm_service,
    )

    assert result.status == "FAIL"
    assert result.abstention_correct is False


def test_evaluate_test_case_handles_retriever_exception():
    test_case = make_test_case()

    retriever = Mock()
    retriever.retrieve.side_effect = RuntimeError("Retrieval unavailable")

    llm_service = Mock()

    result = evaluation.evaluate_test_case(
        test_case,
        retriever,
        llm_service,
    )

    assert result.status == "ERROR"
    assert result.passed is False
    assert result.error == "Retrieval unavailable"
    assert result.facts_passed == 0
    assert result.facts_total == 1

    llm_service.generate_answer.assert_not_called()


def test_evaluate_test_case_handles_llm_exception():
    test_case = make_test_case()

    retriever = Mock()
    retriever.retrieve.return_value = []

    llm_service = Mock()
    llm_service.generate_answer.side_effect = RuntimeError("LLM unavailable")

    result = evaluation.evaluate_test_case(
        test_case,
        retriever,
        llm_service,
    )

    assert result.status == "ERROR"
    assert result.error == "LLM unavailable"
    assert result.passed is False


# ---------------------------------------------------------------------
# print_results
# ---------------------------------------------------------------------


def test_print_results_displays_aggregate_metrics(capsys):
    results = [
        evaluation.AnswerEvaluationResult(
            test_id="ANS-001",
            expected_outcome="SUPPORTED",
            actual_abstained=False,
            expected_abstained=False,
            facts_passed=2,
            facts_total=2,
            citation_precision=1.0,
            citation_coverage=True,
            abstention_correct=True,
            status="PASS",
            passed=True,
        ),
        evaluation.AnswerEvaluationResult(
            test_id="ANS-002",
            expected_outcome="NOT_FOUND",
            actual_abstained=True,
            expected_abstained=True,
            facts_passed=1,
            facts_total=2,
            citation_precision=0.5,
            citation_coverage=True,
            abstention_correct=True,
            status="FAIL",
            passed=False,
        ),
        evaluation.AnswerEvaluationResult(
            test_id="ANS-003",
            expected_outcome="SUPPORTED",
            actual_abstained=False,
            expected_abstained=False,
            facts_passed=0,
            facts_total=1,
            citation_precision=0.0,
            citation_coverage=False,
            abstention_correct=False,
            status="ERROR",
            passed=False,
            error="LLM unavailable",
        ),
    ]

    evaluation.print_results(results)

    output = capsys.readouterr().out

    assert "ANSWER QUALITY EVALUATION" in output
    assert "AGGREGATE METRICS" in output
    assert "Total test cases:" in output
    assert "Cases evaluated:" in output
    assert "Infrastructure errors:" in output
    assert "Test cases passed:" in output
    assert "LLM unavailable" in output

    # Infrastructure errors must not count toward quality metrics.
    assert "Total test cases:         3" in output
    assert "Cases evaluated:          2" in output
    assert "Infrastructure errors:    1" in output
    assert "Test cases passed:        1/2" in output


def test_print_results_handles_empty_results(capsys):
    evaluation.print_results([])

    output = capsys.readouterr().out

    assert "Total test cases:" in output
    assert "Overall pass rate: N/A" in output
    assert "Citation precision: N/A" in output
    assert "Reference coverage: N/A" in output
    assert "Abstention accuracy: N/A" in output
