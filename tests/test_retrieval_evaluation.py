
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from app.evaluation import evaluate as evaluation


def make_question(**overrides):
    """Build a valid supported retrieval evaluation question."""
    question = {
        "id": "TEST-001",
        "query": "What is the minimum fixed deposit amount?",
        "expected_outcome": "SUPPORTED",
        "expected_sources": ["sample_1.pdf"],
        "expected_pages": [1],
        "required_terms": ["₹1,000"],
    }
    question.update(overrides)
    return question


def make_chunk(
    source="sample_1.pdf",
    page=1,
    content="The minimum fixed deposit amount is ₹1,000.",
):
    """Build a lightweight retrieved document result."""
    return SimpleNamespace(
        source=source,
        page=page,
        content=content,
    )


# ---------------------------------------------------------------------
# Dataset loading and validation
# ---------------------------------------------------------------------

def test_load_test_questions_successfully(tmp_path, monkeypatch):
    questions = [make_question()]
    file_path = tmp_path / "questions.json"
    file_path.write_text(json.dumps(questions), encoding="utf-8")

    monkeypatch.setattr(evaluation, "EVALUATION_FILE", file_path)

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


@pytest.mark.parametrize("content", ["[]", "{}", "null"])
def test_load_test_questions_rejects_empty_or_non_list_data(
    tmp_path,
    monkeypatch,
    content,
):
    file_path = tmp_path / "questions.json"
    file_path.write_text(content, encoding="utf-8")

    monkeypatch.setattr(evaluation, "EVALUATION_FILE", file_path)

    with pytest.raises(ValueError):
        evaluation.load_test_questions()


def test_load_test_questions_rejects_missing_required_fields(
    tmp_path,
    monkeypatch,
):
    file_path = tmp_path / "questions.json"
    file_path.write_text(
        json.dumps([{"id": "TEST-001", "query": "Question?"}]),
        encoding="utf-8",
    )

    monkeypatch.setattr(evaluation, "EVALUATION_FILE", file_path)

    with pytest.raises(ValueError, match="missing fields"):
        evaluation.load_test_questions()


def test_load_test_questions_rejects_duplicate_ids(
    tmp_path,
    monkeypatch,
):
    questions = [
        make_question(),
        make_question(query="Another question"),
    ]

    file_path = tmp_path / "questions.json"
    file_path.write_text(json.dumps(questions), encoding="utf-8")

    monkeypatch.setattr(evaluation, "EVALUATION_FILE", file_path)

    with pytest.raises(ValueError, match="Duplicate"):
        evaluation.load_test_questions()


def test_load_test_questions_rejects_invalid_outcome(
    tmp_path,
    monkeypatch,
):
    question = make_question(expected_outcome="UNKNOWN")

    file_path = tmp_path / "questions.json"
    file_path.write_text(json.dumps([question]), encoding="utf-8")

    monkeypatch.setattr(evaluation, "EVALUATION_FILE", file_path)

    with pytest.raises(ValueError, match="invalid expected_outcome"):
        evaluation.load_test_questions()


@pytest.mark.parametrize("query", ["", " ", "\n"])
def test_load_test_questions_rejects_empty_query(
    tmp_path,
    monkeypatch,
    query,
):
    question = make_question(query=query)

    file_path = tmp_path / "questions.json"
    file_path.write_text(json.dumps([question]), encoding="utf-8")

    monkeypatch.setattr(evaluation, "EVALUATION_FILE", file_path)

    with pytest.raises(ValueError, match="query must not be empty"):
        evaluation.load_test_questions()


def test_load_test_questions_requires_evidence_terms_for_not_found(
    tmp_path,
    monkeypatch,
):
    question = {
        "id": "TEST-009",
        "query": "Does a demat account exist?",
        "expected_outcome": "NOT_FOUND",
    }

    file_path = tmp_path / "questions.json"
    file_path.write_text(json.dumps([question]), encoding="utf-8")

    monkeypatch.setattr(evaluation, "EVALUATION_FILE", file_path)

    with pytest.raises(ValueError, match="requires evidence_terms"):
        evaluation.load_test_questions()


def test_load_test_questions_requires_expected_fields_for_supported(
    tmp_path,
    monkeypatch,
):
    question = {
        "id": "TEST-001",
        "query": "What is the minimum deposit?",
        "expected_outcome": "SUPPORTED",
    }

    file_path = tmp_path / "questions.json"
    file_path.write_text(json.dumps([question]), encoding="utf-8")

    monkeypatch.setattr(evaluation, "EVALUATION_FILE", file_path)

    with pytest.raises(ValueError, match="missing fields"):
        evaluation.load_test_questions()


def test_load_test_questions_requires_negation_terms_for_unsupported(
    tmp_path,
    monkeypatch,
):
    question = make_question(
        expected_outcome="EXPLICITLY_UNSUPPORTED",
        negation_terms=[],
    )

    file_path = tmp_path / "questions.json"
    file_path.write_text(json.dumps([question]), encoding="utf-8")

    monkeypatch.setattr(evaluation, "EVALUATION_FILE", file_path)

    with pytest.raises(ValueError, match="requires negation_terms"):
        evaluation.load_test_questions()


# ---------------------------------------------------------------------
# Evidence matching and ranking
# ---------------------------------------------------------------------

def test_matches_expected_evidence():
    question = make_question()
    chunk = make_chunk()

    assert evaluation.matches_expected_evidence(chunk, question) is True


def test_matches_expected_evidence_rejects_wrong_source():
    question = make_question()
    chunk = make_chunk(source="sample_2.pdf")

    assert evaluation.matches_expected_evidence(chunk, question) is False


def test_matches_expected_evidence_rejects_wrong_page():
    question = make_question()
    chunk = make_chunk(page=2)

    assert evaluation.matches_expected_evidence(chunk, question) is False


def test_matches_expected_evidence_rejects_missing_required_term():
    question = make_question()
    chunk = make_chunk(content="The minimum deposit is available.")

    assert evaluation.matches_expected_evidence(chunk, question) is False


def test_matches_expected_evidence_requires_negation_for_unsupported():
    question = make_question(
        expected_outcome="EXPLICITLY_UNSUPPORTED",
        required_terms=["cryptocurrency trading"],
        negation_terms=["does not offer cryptocurrency trading"],
    )
    chunk = make_chunk(
        content="The bank discusses cryptocurrency trading."
    )

    assert evaluation.matches_expected_evidence(chunk, question) is False


def test_matches_expected_evidence_accepts_explicit_negation():
    question = make_question(
        expected_outcome="EXPLICITLY_UNSUPPORTED",
        required_terms=["cryptocurrency trading"],
        negation_terms=["does not offer cryptocurrency trading"],
    )
    chunk = make_chunk(
        content="The bank does not offer cryptocurrency trading."
    )

    assert evaluation.matches_expected_evidence(chunk, question) is True


def test_find_evidence_rank_returns_first_matching_rank():
    question = make_question()

    results = [
        make_chunk(content="Unrelated information."),
        make_chunk(),
        make_chunk(),
    ]

    assert evaluation.find_evidence_rank(results, question) == 2


def test_find_evidence_rank_returns_none_when_no_match():
    question = make_question()

    results = [
        make_chunk(content="Unrelated information."),
        make_chunk(source="sample_2.pdf"),
    ]

    assert evaluation.find_evidence_rank(results, question) is None


def test_find_unexpected_evidence_rank_returns_first_match():
    results = [
        make_chunk(content="General banking information."),
        make_chunk(content="Demat account services are unavailable."),
        make_chunk(content="Demat account information."),
    ]

    rank = evaluation.find_unexpected_evidence_rank(
        results,
        ["demat account"],
    )

    assert rank == 2


def test_find_unexpected_evidence_rank_returns_none():
    results = [
        make_chunk(content="General banking information."),
        make_chunk(content="Fixed deposit information."),
    ]

    assert evaluation.find_unexpected_evidence_rank(
        results,
        ["demat account"],
    ) is None


# ---------------------------------------------------------------------
# Query evaluation
# ---------------------------------------------------------------------

def test_evaluate_query_supported_question():
    question = make_question()
    retriever = Mock()
    retriever.retrieve.return_value = [
        make_chunk(content="Unrelated information."),
        make_chunk(),
    ]

    result = evaluation.evaluate_query(retriever, question)

    retriever.retrieve.assert_called_once_with(
        query=question["query"],
        top_k=evaluation.TOP_K,
    )

    assert result["passed"] is True
    assert result["retrieved_count"] == 2
    assert result["evidence_rank"] == 2
    assert result["matched_source"] == "sample_1.pdf"
    assert result["matched_page"] == 1


def test_evaluate_query_not_found_passes_without_matching_evidence():
    question = {
        "id": "TEST-009",
        "query": "Does the bank provide demat accounts?",
        "expected_outcome": "NOT_FOUND",
        "evidence_terms": ["demat account"],
    }

    retriever = Mock()
    retriever.retrieve.return_value = [
        make_chunk(content="Fixed deposit information."),
    ]

    result = evaluation.evaluate_query(retriever, question)

    assert result["passed"] is True
    assert result["evidence_rank"] is None
    assert result["retrieved_count"] == 1


def test_evaluate_query_not_found_fails_when_evidence_is_retrieved():
    question = {
        "id": "TEST-009",
        "query": "Does the bank provide demat accounts?",
        "expected_outcome": "NOT_FOUND",
        "evidence_terms": ["demat account"],
    }

    retriever = Mock()
    retriever.retrieve.return_value = [
        make_chunk(content="Demat account services are available."),
    ]

    result = evaluation.evaluate_query(retriever, question)

    assert result["passed"] is False
    assert result["evidence_rank"] == 1


# ---------------------------------------------------------------------
# Ranking metrics
# ---------------------------------------------------------------------

def test_calculate_ranking_metrics():
    metrics = evaluation.calculate_ranking_metrics(
        [1, 2, 4, None]
    )

    assert metrics["Hit@1"] == 0.25
    assert metrics["Hit@3"] == 0.50
    assert metrics["Hit@5"] == 0.75
    assert metrics["MRR"] == pytest.approx(0.4375)


def test_calculate_ranking_metrics_with_empty_ranks():
    metrics = evaluation.calculate_ranking_metrics([])

    assert metrics == {
        "Hit@1": 0.0,
        "Hit@3": 0.0,
        "Hit@5": 0.0,
        "MRR": 0.0,
    }


def test_print_ranking_metrics(capsys):
    evaluation.print_ranking_metrics(
        "SUPPORTED TESTS",
        [1, 2, None],
    )

    output = capsys.readouterr().out

    assert "SUPPORTED TESTS (3 cases)" in output
    assert "Hit@1: 33.33%" in output
    assert "Hit@3: 66.67%" in output
