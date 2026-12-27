
import json
import logging
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.services.llm_service import get_llm_service
from app.services.retriever import get_retriever

logger = logging.getLogger(__name__)

EVALUATION_DIR = Path(__file__).resolve().parent
QUESTIONS_FILE = EVALUATION_DIR / "test_questions.json"
ANSWERS_FILE = EVALUATION_DIR / "test_answers.json"

TOP_K = 5


@dataclass(frozen=True)
class AnswerEvaluationResult:
    """Stores deterministic evaluation results for one test case."""

    test_id: str
    expected_outcome: str
    actual_abstained: bool
    expected_abstained: bool
    facts_passed: int
    facts_total: int
    citation_precision: float
    citation_coverage: bool
    abstention_correct: bool
    status: str
    passed: bool
    error: str | None = None


def load_json_file(file_path: Path) -> Any:
    """Load a JSON evaluation dataset."""

    try:
        with file_path.open("r", encoding="utf-8") as file:
            return json.load(file)

    except FileNotFoundError as exc:
        raise FileNotFoundError(
            f"Evaluation dataset not found: {file_path}"
        ) from exc

    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Invalid JSON in evaluation dataset: {file_path}"
        ) from exc


def load_test_cases() -> list[dict[str, Any]]:
    """
    Combine questions with their corresponding answer expectations.

    Questions use the question-based dataset schema.
    Answer expectations provide expected outcomes, facts,
    source-page references, and abstention requirements.
    """

    question_data = load_json_file(QUESTIONS_FILE)
    answer_expectations = load_json_file(ANSWERS_FILE)

    # Support the current question dataset structure.
    if isinstance(question_data, dict):
        questions = question_data.get("test_cases")

        if not isinstance(questions, list):
            raise ValueError(
                "Question dataset must contain a 'test_cases' list."
            )

    elif isinstance(question_data, list):
        questions = question_data

    else:
        raise ValueError(
            "Question dataset must be a JSON object or list."
        )

    if not isinstance(answer_expectations, list):
        raise ValueError(
            "Answer expectations must be a JSON list."
        )

    questions_by_id: dict[str, dict[str, Any]] = {}

    for question in questions:
        if not isinstance(question, dict):
            raise ValueError("Every question must be a JSON object.")

        test_id = question.get("id")

        # The current dataset uses 'question', not 'query'.
        query = question.get("question", question.get("query"))

        if (
            not isinstance(test_id, str)
            or not test_id.strip()
            or not isinstance(query, str)
            or not query.strip()
        ):
            raise ValueError(
                "Every question must contain a valid id "
                "and non-empty question."
            )

        if test_id in questions_by_id:
            raise ValueError(f"Duplicate question ID: {test_id}")

        # Normalize the question field for the evaluator.
        questions_by_id[test_id] = {
            **question,
            "query": query.strip(),
        }

    answer_ids: set[str] = set()
    test_cases: list[dict[str, Any]] = []

    required_fields = (
        "expected_outcome",
        "expected_answer_facts",
        "expected_references",
        "expected_abstained",
    )

    for expectation in answer_expectations:
        if not isinstance(expectation, dict):
            raise ValueError(
                "Every answer expectation must be a JSON object."
            )

        test_id = expectation.get("id")

        if not isinstance(test_id, str) or not test_id.strip():
            raise ValueError(
                "Every answer expectation must contain a valid id."
            )

        if test_id in answer_ids:
            raise ValueError(
                f"Duplicate answer expectation ID: {test_id}"
            )

        answer_ids.add(test_id)

        question = questions_by_id.get(test_id)

        if question is None:
            raise ValueError(
                f"No matching question found for answer test: {test_id}"
            )

        question_outcome = question.get("expected_outcome")

        if (
            question_outcome is not None
            and question_outcome != expectation.get("expected_outcome")
        ):
            raise ValueError(
                f"Expected outcome mismatch for {test_id}."
            )

        # Validate required answer expectation fields.
        for field in required_fields:
            if field not in expectation:
                raise ValueError(
                    f"Missing field '{field}' in answer test {test_id}."
                )

        if expectation["expected_outcome"] not in {
            "SUPPORTED",
            "EXPLICITLY_UNSUPPORTED",
            "NOT_FOUND",
        }:
            raise ValueError(
                f"Invalid expected_outcome in {test_id}."
            )

        if not isinstance(
            expectation["expected_answer_facts"], list
        ):
            raise ValueError(
                f"expected_answer_facts must be a list in {test_id}."
            )

        if not isinstance(
            expectation["expected_references"], list
        ):
            raise ValueError(
                f"expected_references must be a list in {test_id}."
            )

        if not isinstance(expectation["expected_abstained"], bool):
            raise ValueError(
                f"expected_abstained must be a boolean in {test_id}."
            )

        # Only NOT_FOUND cases should require abstention.
        should_abstain = (
            expectation["expected_outcome"] == "NOT_FOUND"
        )

        if expectation["expected_abstained"] != should_abstain:
            raise ValueError(
                f"Abstention expectation conflicts with outcome "
                f"for {test_id}."
            )

        # The evaluator expects individual source-page pairs.
        for reference in expectation["expected_references"]:
            if (
                not isinstance(reference, dict)
                or not isinstance(reference.get("source"), str)
                or not isinstance(reference.get("page"), int)
                or isinstance(reference.get("page"), bool)
                or reference["page"] < 1
            ):
                raise ValueError(
                    f"Invalid source-page reference in {test_id}. "
                    "Expected {'source': str, 'page': int}."
                )

        test_cases.append({
            **question,
            **expectation,
        })

    question_ids = set(questions_by_id)

    if answer_ids != question_ids:
        missing = question_ids - answer_ids
        unexpected = answer_ids - question_ids

        raise ValueError(
            "Question and answer dataset IDs do not match. "
            f"Missing expectations: {sorted(missing)}; "
            f"Unexpected expectations: {sorted(unexpected)}"
        )

    return test_cases



def normalize_text(value: str) -> str:
    """Normalize text for case-insensitive fact comparisons."""

    normalized = unicodedata.normalize("NFKC", value).casefold()

    # Remove whitespace between the Indian rupee symbol and the amount.
    normalized = re.sub(r"₹\s+(?=\d)", "₹", normalized)
    # Remove common Markdown formatting markers.
    normalized = re.sub(r"[*_`~]", "", normalized)

    # Normalize whitespace around percentage and arithmetic symbols.
    normalized = re.sub(r"\s*([+%])\s*", r"\1", normalized)

    return " ".join(normalized.split())


def check_answer_facts(
    answer: str,
    expected_facts: list[str],
) -> tuple[int, int]:
    """
    Check whether each expected fact occurs in the generated answer.

    This is a literal fact-presence check, not semantic verification.
    """

    normalized_answer = normalize_text(answer)

    passed = sum(
        1
        for fact in expected_facts
        if normalize_text(fact) in normalized_answer
    )

    return passed, len(expected_facts)


def normalize_reference(
    source: str,
    page: int | None,
) -> tuple[str, int | None]:
    """Normalize a source-page pair for citation comparison."""

    return Path(source).name.casefold(), page


def evaluate_citations(
    actual_references: list[Any],
    expected_references: list[dict[str, Any]],
) -> tuple[float, bool]:
    """
    Evaluate citation precision and coverage.

    Citation precision measures the proportion of returned citations
    that match expected source-page references.

    Citation coverage passes only when every expected source-page
    reference is included in the returned citations.

    If no references are expected, coverage passes only when the
    generated answer returns no citations.
    """

    expected_set = {
        normalize_reference(reference["source"], reference.get("page"))
        for reference in expected_references
    }

    actual_set = {
        normalize_reference(reference.source, reference.page)
        for reference in actual_references
    }

    if not actual_set:
        precision = 1.0 if not expected_set else 0.0
    else:
        precision = len(actual_set & expected_set) / len(actual_set)

    if not expected_set:
        coverage = not actual_set
    else:
        coverage = expected_set.issubset(actual_set)

    return precision, coverage


def evaluate_test_case(
    test_case: dict[str, Any],
    retriever: Any,
    llm_service: Any,
) -> AnswerEvaluationResult:
    """Run retrieval and answer generation for one evaluation case."""

    test_id = test_case["id"]
    expected_outcome = test_case["expected_outcome"]
    expected_facts = test_case["expected_answer_facts"]
    expected_references = test_case["expected_references"]
    expected_abstained = test_case["expected_abstained"]

    try:
        retrieved_chunks = retriever.retrieve(
            query=test_case["query"],
            top_k=TOP_K,
        )

        result = llm_service.generate_answer(
            question=test_case["query"],
            retrieved_chunks=retrieved_chunks,
        )

        facts_passed, facts_total = check_answer_facts(
            result.answer,
            expected_facts,
        )

        citation_precision, citation_coverage = evaluate_citations(
            result.sources,
            expected_references,
        )

        abstention_correct = result.abstained == expected_abstained

        facts_correct = facts_passed == facts_total
        citations_correct = (
            citation_precision == 1.0 and citation_coverage
        )

        passed = (
            facts_correct
            and citations_correct
            and abstention_correct
        )

        # Log generated answers and citations for failed test cases.
        if not passed:
            logger.warning(
                "Failed test %s | Answer: %s | Actual references: %s",
                test_id,
                result.answer,
                [
                    (source.source, source.page)
                    for source in result.sources
                ],
            )

        return AnswerEvaluationResult(
            test_id=test_id,
            expected_outcome=expected_outcome,
            actual_abstained=result.abstained,
            expected_abstained=expected_abstained,
            facts_passed=facts_passed,
            facts_total=facts_total,
            citation_precision=citation_precision,
            citation_coverage=citation_coverage,
            abstention_correct=abstention_correct,
            status="PASS" if passed else "FAIL",
            passed=passed,
        )

    except Exception as exc:
        logger.exception("Answer evaluation failed for %s", test_id)

        return AnswerEvaluationResult(
            test_id=test_id,
            expected_outcome=expected_outcome,
            actual_abstained=False,
            expected_abstained=expected_abstained,
            facts_passed=0,
            facts_total=len(expected_facts),
            citation_precision=0.0,
            citation_coverage=False,
            abstention_correct=False,
            status="ERROR",
            passed=False,
            error=str(exc),
        )


def print_results(results: list[AnswerEvaluationResult]) -> None:
    """Print individual results and aggregate evaluation metrics."""

    print("\nANSWER QUALITY EVALUATION")
    print("=" * 88)

    for result in results:
        print(
            f"{result.test_id} | {result.status} | "
            f"Facts: {result.facts_passed}/{result.facts_total} | "
            f"Citation precision: {result.citation_precision:.0%} | "
            f"Citation coverage: "
            f"{'PASS' if result.citation_coverage else 'FAIL'} | "
            f"Abstention: "
            f"{'PASS' if result.abstention_correct else 'FAIL'}"
        )

        if result.error:
            print(f"  Error: {result.error}")

    # Infrastructure errors are excluded from answer-quality metrics.
    evaluated_results = [
        result for result in results
        if result.status != "ERROR"
    ]

    total = len(results)
    evaluated = len(evaluated_results)
    errors = total - evaluated

    passed = sum(
        result.status == "PASS"
        for result in evaluated_results
    )

    total_facts = sum(
        result.facts_total
        for result in evaluated_results
    )

    passed_facts = sum(
        result.facts_passed
        for result in evaluated_results
    )

    precision_values = [
        result.citation_precision
        for result in evaluated_results
    ]

    citation_coverage_count = sum(
        result.citation_coverage
        for result in evaluated_results
    )

    abstention_correct_count = sum(
        result.abstention_correct
        for result in evaluated_results
    )

    print("\nAGGREGATE METRICS")
    print("-" * 88)
    print(f"Total test cases:         {total}")
    print(f"Cases evaluated:          {evaluated}")
    print(f"Infrastructure errors:    {errors}")
    print(f"Test cases passed:        {passed}/{evaluated}")

    print(
        f"Overall pass rate:        "
        f"{passed / evaluated:.2%}"
        if evaluated
        else "Overall pass rate: N/A"
    )

    print(
        f"Fact coverage:            "
        f"{passed_facts}/{total_facts}"
    )

    print(
        f"Citation precision:       "
        f"{sum(precision_values) / len(precision_values):.2%}"
        if precision_values
        else "Citation precision: N/A"
    )

    print(
        f"Reference coverage:       "
        f"{citation_coverage_count}/{evaluated}"
        if evaluated
        else "Reference coverage: N/A"
    )

    print(
        f"Abstention accuracy:      "
        f"{abstention_correct_count}/{evaluated}"
        if evaluated
        else "Abstention accuracy: N/A"
    )

    print("=" * 88)


def main() -> None:
    """Run the complete answer-quality evaluation."""

    logging.basicConfig(level=logging.INFO)

    test_cases = load_test_cases()

    retriever = get_retriever()
    llm_service = get_llm_service()

    results = [
        evaluate_test_case(test_case, retriever, llm_service)
        for test_case in test_cases
    ]

    print_results(results)

    if any(result.status != "PASS" for result in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
