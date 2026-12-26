"""Evaluate retrieval quality for supported, excluded, and undocumented queries."""

import json
from pathlib import Path
from typing import Any

from app.services.retriever import get_retriever


EVALUATION_FILE = Path(__file__).with_name("test_questions.json")
TOP_K = 5

VALID_OUTCOMES = {
    "SUPPORTED",
    "EXPLICITLY_UNSUPPORTED",
    "NOT_FOUND",
}


def load_test_questions() -> list[dict[str, Any]]:
    """Load and validate the retrieval evaluation dataset."""
    if not EVALUATION_FILE.exists():
        raise FileNotFoundError(
            f"Evaluation file not found: {EVALUATION_FILE}"
        )

    questions = json.loads(EVALUATION_FILE.read_text(encoding="utf-8"))

    if not isinstance(questions, list) or not questions:
        raise ValueError("Evaluation dataset must be a non-empty JSON list.")

    seen_ids: set[str] = set()

    for question in questions:
        required_fields = {"id", "query", "expected_outcome"}
        missing_fields = required_fields - question.keys()

        if missing_fields:
            raise ValueError(
                f"Test case is missing fields: {sorted(missing_fields)}"
            )

        test_id = question["id"]
        outcome = question["expected_outcome"]

        if test_id in seen_ids:
            raise ValueError(f"Duplicate test case ID: {test_id}")

        seen_ids.add(test_id)

        if outcome not in VALID_OUTCOMES:
            raise ValueError(
                f"{test_id}: invalid expected_outcome '{outcome}'."
            )

        if not isinstance(question["query"], str) or not question["query"].strip():
            raise ValueError(f"{test_id}: query must not be empty.")

        if outcome == "NOT_FOUND":
            if not question.get("evidence_terms"):
                raise ValueError(
                    f"{test_id}: NOT_FOUND requires evidence_terms."
                )
        else:
            required_fields = {
                "expected_sources",
                "expected_pages",
                "required_terms",
            }
            missing_fields = required_fields - question.keys()

            if missing_fields:
                raise ValueError(
                    f"{test_id}: missing fields {sorted(missing_fields)}."
                )

            if outcome == "EXPLICITLY_UNSUPPORTED":
                negation_terms = question.get("negation_terms", [])

                if not negation_terms:
                    raise ValueError(
                        f"{test_id}: EXPLICITLY_UNSUPPORTED "
                        "requires negation_terms."
                    )

    return questions


def matches_expected_evidence(
    result: Any,
    question: dict[str, Any],
) -> bool:
    """Check whether a retrieved chunk contains the expected evidence."""
    expected_sources = {
        Path(source).name
        for source in question["expected_sources"]
    }

    source_matches = Path(result.source).name in expected_sources
    page_matches = result.page in question["expected_pages"]

    content = result.content.casefold()

    terms_match = all(
        term.casefold() in content
        for term in question["required_terms"]
    )

    negation_matches = True

    if question["expected_outcome"] == "EXPLICITLY_UNSUPPORTED":
        negation_matches = any(
            term.casefold() in content
            for term in question["negation_terms"]
        )

    return (
        source_matches
        and page_matches
        and terms_match
        and negation_matches
    )

def find_evidence_rank(
    results: list[Any],
    question: dict[str, Any],
) -> int | None:
    """Return the one-based rank of the first matching evidence chunk."""
    for rank, result in enumerate(results, start=1):
        if matches_expected_evidence(result, question):
            return rank

    return None


def find_unexpected_evidence_rank(
    results: list[Any],
    evidence_terms: list[str],
) -> int | None:
    """Find the first result containing a manually labelled evidence phrase."""
    normalized_terms = [term.casefold() for term in evidence_terms]

    for rank, result in enumerate(results, start=1):
        content = result.content.casefold()

        if any(term in content for term in normalized_terms):
            return rank

    return None


def evaluate_query(
    retriever: Any,
    question: dict[str, Any],
) -> dict[str, Any]:
    """Evaluate one query according to its expected outcome."""
    results = retriever.retrieve(
        query=question["query"],
        top_k=TOP_K,
    )

    outcome = question["expected_outcome"]

    if outcome == "NOT_FOUND":
        unexpected_rank = find_unexpected_evidence_rank(
            results,
            question["evidence_terms"],
        )

        passed = unexpected_rank is None

        return {
            "id": question["id"],
            "outcome": outcome,
            "passed": passed,
            "retrieved_count": len(results),
            "evidence_rank": unexpected_rank,
        }

    evidence_rank = find_evidence_rank(results, question)

    return {
        "id": question["id"],
        "outcome": outcome,
        "passed": evidence_rank is not None,
        "retrieved_count": len(results),
        "evidence_rank": evidence_rank,
        "matched_source": (
            results[evidence_rank - 1].source
            if evidence_rank is not None
            else None
        ),
        "matched_page": (
            results[evidence_rank - 1].page
            if evidence_rank is not None
            else None
        ),
    }


def calculate_ranking_metrics(
    ranks: list[int | None],
) -> dict[str, float]:
    """Calculate Hit@K and MRR for a group of evidence retrieval tests."""
    if not ranks:
        return {
            "Hit@1": 0.0,
            "Hit@3": 0.0,
            "Hit@5": 0.0,
            "MRR": 0.0,
        }

    total = len(ranks)

    return {
        "Hit@1": sum(rank is not None and rank <= 1 for rank in ranks) / total,
        "Hit@3": sum(rank is not None and rank <= 3 for rank in ranks) / total,
        "Hit@5": sum(rank is not None and rank <= 5 for rank in ranks) / total,
        "MRR": sum(
            1 / rank if rank is not None else 0.0
            for rank in ranks
        ) / total,
    }


def print_ranking_metrics(
    title: str,
    ranks: list[int | None],
) -> None:
    """Print ranking metrics for one evaluation category."""
    metrics = calculate_ranking_metrics(ranks)

    print(f"\n{title} ({len(ranks)} cases)")
    print("-" * 45)

    for metric, value in metrics.items():
        print(f"{metric}: {value:.2%}")


def main() -> None:
    """Run the retrieval evaluation and print grouped results."""
    questions = load_test_questions()
    retriever = get_retriever()

    results = [
        evaluate_query(retriever, question)
        for question in questions
    ]

    print("\nRETRIEVAL EVALUATION")
    print("=" * 65)

    for result in results:
        status = "PASS" if result["passed"] else "FAIL"
        rank = result["evidence_rank"]

        print(
            f"{result['id']} | {result['outcome']} | {status}"
            f" | Retrieved: {result['retrieved_count']}"
            f" | Evidence rank: {rank if rank is not None else 'N/A'}"
        )

        if result.get("matched_source"):
            print(
                f"    Source: {result['matched_source']}"
                f" | Page: {result['matched_page']}"
            )

    supported_ranks = [
        result["evidence_rank"]
        for result in results
        if result["outcome"] == "SUPPORTED"
    ]

    unsupported_ranks = [
        result["evidence_rank"]
        for result in results
        if result["outcome"] == "EXPLICITLY_UNSUPPORTED"
    ]

    not_found_results = [
        result
        for result in results
        if result["outcome"] == "NOT_FOUND"
    ]

    print_ranking_metrics(
        "SUPPORTED ANSWER RETRIEVAL",
        supported_ranks,
    )

    print_ranking_metrics(
        "EXPLICIT EXCLUSION EVIDENCE RETRIEVAL",
        unsupported_ranks,
    )

    if not_found_results:
        passed = sum(result["passed"] for result in not_found_results)

        print("\nNOT-FOUND RETRIEVAL CHECK")
        print("-" * 45)
        print(
            f"Passed: {passed}/{len(not_found_results)} "
            f"({passed / len(not_found_results):.2%})"
        )

    failed = [result for result in results if not result["passed"]]

    print("\n" + "=" * 65)
    print(f"Overall: {len(results) - len(failed)}/{len(results)} passed")

    if failed:
        print("Failed cases:", ", ".join(result["id"] for result in failed))
    else:
        print("All retrieval evaluation cases passed.")


if __name__ == "__main__":
    main()
