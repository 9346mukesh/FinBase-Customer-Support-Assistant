
"""
Evaluate retrieval quality for the FinBase customer-support RAG system.

Run from the backend directory:
    python -m app.evaluation.evaluate

Relevance definition:
    A retrieved chunk is relevant when its source PDF filename and page
    number match an expected source-page reference in test_questions.json.

Reference matching:
    - Default match_type="all": every listed page is a required evidence
      requirement. This preserves the original dataset behavior.
    - match_type="any": at least one listed page must be retrieved to
      satisfy that evidence requirement.
    - Multiple reference objects represent independent requirements.

Metrics:
    - Hit@1, Hit@3, Hit@5
    - PagePrecision@5
    - Recall@5
    - Mean Reciprocal Rank (MRR)

Important:
    Page precision uses unique source-page pairs.
    Recall measures satisfied evidence requirements.
    Hit@K and MRR use the original chunk ranking.

    Questions marked should_abstain=True are excluded from retrieval
    relevance metrics because the dataset does not contain negative
    relevance labels for those questions.
"""

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from typing import Any

from app.services.retriever import get_retriever


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

EVALUATION_FILE = Path(__file__).with_name("test_questions.json")

TOP_K = 5

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Evaluation data structures
# ---------------------------------------------------------------------------

SourcePage = tuple[str, int]
ReferenceGroup = frozenset[SourcePage]


@dataclass(frozen=True)
class QueryEvaluation:
    """Stores retrieval evaluation results for one question."""

    question_id: str
    question: str
    retrieved_count: int
    first_relevant_rank: int | None
    hit_at_1: int
    hit_at_3: int
    hit_at_5: int
    page_precision_at_5: float
    chunk_precision_at_5: float
    recall_at_5: float
    reciprocal_rank: float
    retrieved_pages: tuple[SourcePage, ...]
    expected_pages: tuple[SourcePage, ...]


# ---------------------------------------------------------------------------
# Dataset loading and validation
# ---------------------------------------------------------------------------

def validate_reference(
    reference: Any,
    question_id: str,
) -> tuple[str, list[int], str]:
    """
    Validate one expected reference.

    Returns:
        A tuple containing normalized source text, page numbers,
        and the reference matching strategy.
    """

    if not isinstance(reference, dict):
        raise ValueError(
            f"{question_id}: each reference must be an object."
        )

    source = reference.get("source")
    pages = reference.get("pages")
    match_type = reference.get("match_type", "all")

    if not isinstance(source, str) or not source.strip():
        raise ValueError(
            f"{question_id}: reference source is invalid."
        )

    if not isinstance(pages, list) or not pages:
        raise ValueError(
            f"{question_id}: reference pages must be non-empty."
        )

    if any(
        isinstance(page, bool)
        or not isinstance(page, int)
        or page < 1
        for page in pages
    ):
        raise ValueError(
            f"{question_id}: page numbers must be positive integers."
        )

    if len(pages) != len(set(pages)):
        raise ValueError(
            f"{question_id}: duplicate page numbers in a reference."
        )

    if match_type not in ("all", "any"):
        raise ValueError(
            f"{question_id}: match_type must be 'all' or 'any'."
        )

    return source, pages, match_type


def load_test_questions() -> list[dict[str, Any]]:
    """
    Load and validate the evaluation dataset.

    Each test case must contain:
        - id
        - question
        - expected_references
        - expected_facts
        - should_abstain

    Each expected reference supports:
        - source
        - pages
        - section (optional)
        - match_type (optional: "all" or "any")
    """

    if not EVALUATION_FILE.exists():
        raise FileNotFoundError(
            f"Evaluation dataset not found: {EVALUATION_FILE}"
        )

    with EVALUATION_FILE.open("r", encoding="utf-8") as file:
        dataset = json.load(file)

    if not isinstance(dataset, dict):
        raise ValueError("Dataset must be a JSON object.")

    test_cases = dataset.get("test_cases")

    if not isinstance(test_cases, list) or not test_cases:
        raise ValueError(
            "Dataset must contain a non-empty 'test_cases' list."
        )

    declared_total = dataset.get("total_questions")

    if declared_total is not None and (
        isinstance(declared_total, bool)
        or not isinstance(declared_total, int)
        or declared_total != len(test_cases)
    ):
        raise ValueError(
            f"Dataset declares {declared_total} questions, "
            f"but contains {len(test_cases)}."
        )

    seen_ids: set[str] = set()

    for index, case in enumerate(test_cases, start=1):
        if not isinstance(case, dict):
            raise ValueError(
                f"Test case {index} must be an object."
            )

        question_id = case.get("id")
        question = case.get("question")
        references = case.get("expected_references")
        expected_facts = case.get("expected_facts")
        should_abstain = case.get("should_abstain")

        if not isinstance(question_id, str) or not question_id.strip():
            raise ValueError(
                f"Test case {index} has an invalid ID."
            )

        if question_id in seen_ids:
            raise ValueError(
                f"Duplicate question ID: {question_id}"
            )

        seen_ids.add(question_id)

        if not isinstance(question, str) or not question.strip():
            raise ValueError(
                f"{question_id}: question must be a non-empty string."
            )

        if not isinstance(references, list):
            raise ValueError(
                f"{question_id}: expected_references must be a list."
            )

        if not isinstance(expected_facts, list):
            raise ValueError(
                f"{question_id}: expected_facts must be a list."
            )

        if not isinstance(should_abstain, bool):
            raise ValueError(
                f"{question_id}: should_abstain must be a boolean."
            )

        if not should_abstain and not references:
            raise ValueError(
                f"{question_id}: answerable questions must have "
                "at least one expected reference."
            )

        for reference in references:
            validate_reference(reference, question_id)

    logger.info(
        "Loaded and validated %d evaluation questions.",
        len(test_cases),
    )

    return test_cases


# ---------------------------------------------------------------------------
# Source and page normalization
# ---------------------------------------------------------------------------

def normalize_source(source: str) -> str:
    """Normalize a source path to its lowercase PDF filename."""

    return Path(str(source)).name.strip().lower()


def normalize_page(page: Any) -> int | None:
    """Convert a retrieved page value to an integer when possible."""

    if isinstance(page, bool):
        return None

    try:
        normalized = int(page)
    except (TypeError, ValueError):
        return None

    return normalized if normalized >= 1 else None


def get_expected_reference_groups(
    question: dict[str, Any],
) -> list[ReferenceGroup]:
    """
    Build evidence requirements from expected references.

    Each reference object represents an independent requirement.

    For match_type="all":
        Every listed source-page pair becomes a separate requirement.

    For match_type="any":
        All listed source-page pairs belong to one requirement.
        Retrieving any one of them satisfies that requirement.
    """

    groups: list[ReferenceGroup] = []

    for reference in question["expected_references"]:
        source = normalize_source(reference["source"])
        pages = reference["pages"]
        match_type = reference.get("match_type", "all")

        # Preserve the order of pages defined in the evaluation dataset.
        source_pages = list(
            dict.fromkeys(
                (source, page)
                for page in pages
            )
        )

        if not source_pages:
            continue

        if match_type == "any":
            groups.append(frozenset(source_pages))
        else:
            groups.extend(
                frozenset({source_page})
                for source_page in source_pages
            )

    return groups


def get_expected_source_pages(
    question: dict[str, Any],
) -> set[SourcePage]:
    """Build the union of all acceptable expected source-page pairs."""

    return set().union(
        *get_expected_reference_groups(question)
    ) if question["expected_references"] else set()


def get_result_source_pages(result: Any) -> list[SourcePage]:
    """Return every source page represented by one retrieved chunk."""
    source = normalize_source(getattr(result, "source", None))

    if not source:
        return []

    metadata = getattr(result, "metadata", None)
    raw_pages = metadata.get("pages") if isinstance(metadata, dict) else None
    pages: list[int] = []

    if isinstance(raw_pages, list):
        for page in raw_pages:
            normalized = normalize_page(page)

            if normalized is not None:
                pages.append(normalized)

    if not pages:
        normalized = normalize_page(getattr(result, "page", None))

        if normalized is not None:
            pages.append(normalized)

    return [(source, page) for page in pages]


def get_retrieved_source_pages(
    results: list[Any],
) -> list[SourcePage]:
    """
    Extract unique source-page pairs while preserving retrieval order.

    Multiple chunks from the same PDF page are represented once.
    A deduplicated chunk contributes every page stored in its metadata.
    """

    unique_pages: list[SourcePage] = []
    seen_pages: set[SourcePage] = set()

    for result in results:
        for source_page in get_result_source_pages(result):
            if source_page not in seen_pages:
                seen_pages.add(source_page)
                unique_pages.append(source_page)

    return unique_pages


# ---------------------------------------------------------------------------
# Metric calculations
# ---------------------------------------------------------------------------

def find_first_relevant_rank(
    results: list[Any],
    expected_pages: set[SourcePage],
) -> int | None:
    """
    Return the 1-based rank of the first chunk from an expected page.

    Hit@K and MRR use the original chunk ranking rather than the
    deduplicated source-page list.
    """

    for rank, result in enumerate(results, start=1):
        if any(
            source_page in expected_pages
            for source_page in get_result_source_pages(result)
        ):
            return rank

    return None


def calculate_page_precision(
    retrieved_pages: list[SourcePage],
    expected_pages: set[SourcePage],
) -> float:
    """
    Calculate page-level precision over unique source-page pairs.

    A retrieved page is relevant if it appears in any acceptable
    expected reference.
    """

    retrieved_page_set = set(retrieved_pages)

    if not retrieved_page_set:
        return 0.0

    relevant_pages = retrieved_page_set.intersection(expected_pages)

    return len(relevant_pages) / len(retrieved_page_set)


def calculate_chunk_precision(
    results: list[Any],
    expected_pages: set[SourcePage],
) -> float:
    """
    Calculate precision over retrieved chunks, counting repeats.

    A chunk is relevant when any of its pages is expected. Repeated
    chunks from the same page stay in the denominator, so boilerplate
    copies lower precision instead of disappearing through page dedup.
    """

    considered = [
        result
        for result in results
        if get_result_source_pages(result)
    ]

    if not considered:
        return 0.0

    relevant = sum(
        any(
            source_page in expected_pages
            for source_page in get_result_source_pages(result)
        )
        for result in considered
    )

    return relevant / len(considered)


def calculate_group_recall(
    retrieved_pages: list[SourcePage],
    reference_groups: list[ReferenceGroup],
) -> float:
    """
    Calculate recall based on satisfied evidence requirements.

    A requirement is satisfied when at least one of its acceptable
    source-page pairs appears in the retrieved pages.

    All independent requirements must be satisfied for recall to be 1.0.
    """

    if not reference_groups:
        return 0.0

    retrieved_page_set = set(retrieved_pages)

    satisfied_groups = sum(
        bool(group.intersection(retrieved_page_set))
        for group in reference_groups
    )

    return satisfied_groups / len(reference_groups)


def calculate_query_metrics(
    question: dict[str, Any],
    results: list[Any],
) -> QueryEvaluation:
    """Calculate retrieval metrics for one answerable question."""

    reference_groups = get_expected_reference_groups(question)

    expected_pages = set().union(*reference_groups)

    retrieved_pages = get_retrieved_source_pages(results)

    precision = calculate_page_precision(
        retrieved_pages=retrieved_pages,
        expected_pages=expected_pages,
    )
    chunk_precision = calculate_chunk_precision(
        results=results,
        expected_pages=expected_pages,
    )

    recall = calculate_group_recall(
        retrieved_pages=retrieved_pages,
        reference_groups=reference_groups,
    )

    first_rank = find_first_relevant_rank(
        results=results,
        expected_pages=expected_pages,
    )

    hit_at_1 = int(first_rank is not None and first_rank <= 1)
    hit_at_3 = int(first_rank is not None and first_rank <= 3)
    hit_at_5 = int(first_rank is not None and first_rank <= 5)

    reciprocal_rank = (
        1.0 / first_rank
        if first_rank is not None
        else 0.0
    )

    return QueryEvaluation(
        question_id=question["id"],
        question=question["question"],
        retrieved_count=len(results),
        first_relevant_rank=first_rank,
        hit_at_1=hit_at_1,
        hit_at_3=hit_at_3,
        hit_at_5=hit_at_5,
        page_precision_at_5=precision,
        chunk_precision_at_5=chunk_precision,
        recall_at_5=recall,
        reciprocal_rank=reciprocal_rank,
        retrieved_pages=tuple(retrieved_pages),
        expected_pages=tuple(sorted(expected_pages)),
    )


def calculate_aggregate_metrics(
    evaluations: list[QueryEvaluation],
) -> dict[str, float]:
    """Calculate macro-average metrics across evaluated questions."""

    if not evaluations:
        return {
            "hit@1": 0.0,
            "hit@3": 0.0,
            "hit@5": 0.0,
            "page_precision@5": 0.0,
            "chunk_precision@5": 0.0,
            "recall@5": 0.0,
            "mrr": 0.0,
        }

    return {
        "hit@1": mean(item.hit_at_1 for item in evaluations),
        "hit@3": mean(item.hit_at_3 for item in evaluations),
        "hit@5": mean(item.hit_at_5 for item in evaluations),
        "page_precision@5": mean(
            item.page_precision_at_5 for item in evaluations
        ),
        "chunk_precision@5": mean(
            item.chunk_precision_at_5 for item in evaluations
        ),
        "recall@5": mean(
            item.recall_at_5 for item in evaluations
        ),
        "mrr": mean(item.reciprocal_rank for item in evaluations),
    }


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def print_query_results(
    evaluation: QueryEvaluation,
) -> None:
    """Print the metrics and relevant source pages for one question."""

    rank = (
        str(evaluation.first_relevant_rank)
        if evaluation.first_relevant_rank is not None
        else "Not found"
    )

    print(f"\n{evaluation.question_id}: {evaluation.question}")
    print(f"  Retrieved chunks: {evaluation.retrieved_count}")
    print(f"  First relevant rank: {rank}")
    print(f"  Hit@1: {evaluation.hit_at_1}")
    print(f"  Hit@3: {evaluation.hit_at_3}")
    print(f"  Hit@5: {evaluation.hit_at_5}")
    print(
        f"  PagePrecision@5: "
        f"{evaluation.page_precision_at_5:.4f}"
    )
    print(
        f"  ChunkPrecision@5: "
        f"{evaluation.chunk_precision_at_5:.4f}"
    )
    print(f"  Recall@5: {evaluation.recall_at_5:.4f}")
    print(f"  Reciprocal rank: {evaluation.reciprocal_rank:.4f}")

    print("  Retrieved source pages:")

    if evaluation.retrieved_pages:
        for source, page in evaluation.retrieved_pages:
            relevance = (
                "Relevant"
                if (source, page) in evaluation.expected_pages
                else "Not relevant"
            )
            print(f"    - {source}, page {page} ({relevance})")
    else:
        print("    - No valid source-page metadata returned.")


def print_summary(
    metrics: dict[str, float],
    evaluated_count: int,
    abstention_count: int,
) -> None:
    """Print the overall retrieval evaluation summary."""

    print("\n" + "=" * 65)
    print("RETRIEVAL EVALUATION SUMMARY")
    print("=" * 65)

    print(f"Answerable questions evaluated: {evaluated_count}")
    print(f"Abstention questions excluded: {abstention_count}")

    print("\nAggregate metrics (macro averages)")
    print("-" * 65)

    for metric_name, value in metrics.items():
        print(
            f"{metric_name.upper():<20}: "
            f"{value:.4f} ({value * 100:.2f}%)"
        )

    print("-" * 65)
    print(
        "PagePrecision@5: unique retrieved source-page pairs "
        "that match an acceptable reference."
    )
    print(
        "ChunkPrecision@5: retrieved chunks, including repeated pages, "
        "whose evidence matches an acceptable reference."
    )
    print(
        "Recall@5: proportion of expected evidence requirements "
        "satisfied by at least one retrieved page."
    )
    print("Hit@K and MRR use the original chunk ranking.")
    print(
        "Abstention questions are not scored for retrieval relevance "
        "because no negative evidence labels are provided."
    )
    print("=" * 65)


# ---------------------------------------------------------------------------
# Evaluation execution
# ---------------------------------------------------------------------------

def run_evaluation() -> None:
    """Run retrieval evaluation over the complete test dataset."""

    questions = load_test_questions()

    retriever = get_retriever()

    evaluations: list[QueryEvaluation] = []
    abstention_count = 0

    print("\nStarting FinBase retrieval evaluation...")
    print(f"Dataset questions: {len(questions)}")
    print(f"Retrieval top-k: {TOP_K}")

    for question in questions:
        question_id = question["id"]

        # Abstention cases do not have positive relevance labels.
        if question["should_abstain"]:
            abstention_count += 1
            print(
                f"\n{question_id}: ABSTENTION QUESTION "
                "(excluded from retrieval relevance metrics)"
            )
            continue

        print(f"\nEvaluating {question_id}...")

        results = retriever.retrieve(
            query=question["question"],
            top_k=TOP_K,
        )

        evaluation = calculate_query_metrics(
            question=question,
            results=results,
        )

        evaluations.append(evaluation)

        print_query_results(evaluation)

    if not evaluations:
        raise RuntimeError(
            "No answerable questions were available for evaluation."
        )

    aggregate_metrics = calculate_aggregate_metrics(evaluations)

    print_summary(
        metrics=aggregate_metrics,
        evaluated_count=len(evaluations),
        abstention_count=abstention_count,
    )


def main() -> None:
    """Application entry point."""

    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s: %(message)s",
    )

    run_evaluation()


if __name__ == "__main__":
    main()
