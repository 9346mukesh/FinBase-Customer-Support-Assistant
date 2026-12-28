
import re
from dataclasses import dataclass
from pathlib import Path

import pymupdf
from langchain_core.documents import Document
from app.services.preprocessing import clean_text as preprocess_text

DATA_DIRECTORY = Path(__file__).resolve().parents[2] / "data"

DOCUMENT_CATEGORIES = {
    "sample_1.pdf": "fixed_deposits_wealth",
    "sample_2.pdf": "payments_upi",
    "sample_3.pdf": "credit_cards",
    "sample_4.pdf": "savings_banking",
    "sample_5.pdf": "personal_loans",
    "sample_6.pdf": "kyc_security",
}

POSITION_TOLERANCE = 5.0
BOTTOM_PAGE_THRESHOLD = 0.85
TOP_PAGE_THRESHOLD = 0.15


@dataclass
class TableContext:
    """Store information required to detect continued tables."""

    headers: list[str]
    bbox: tuple[float, float, float, float]
    column_count: int
    page_height: float
    page_number: int = 0


def clean_text(text: str) -> str:
    """Normalize extracted currency symbols without changing values."""

    return re.sub(r"(?<![A-Za-z])I(?=\s?\d)", "₹", text)


def _normalize_headers(values: list) -> list[str]:
    """Convert table headers into consistent strings."""

    return [
        str(value).strip() if value else f"Column {index + 1}"
        for index, value in enumerate(values)
    ]


def _is_table_continuation(
    previous: TableContext | None,
    current_table,
    current_page: pymupdf.Page,
) -> bool:
    """Check whether a table continues from the previous page."""

    if previous is None:
        return False

    previous_x0, _, previous_x1, previous_y1 = previous.bbox
    current_x0, current_y0, current_x1, _ = current_table.bbox

    page_height = current_page.rect.height
    current_page_number = current_page.number + 1

    return all(
        [
            previous.page_number == current_page_number - 1,
            previous_y1 >= previous.page_height * BOTTOM_PAGE_THRESHOLD,
            current_y0 <= page_height * TOP_PAGE_THRESHOLD,
            previous.column_count == current_table.col_count,
            abs(previous_x0 - current_x0) <= POSITION_TOLERANCE,
            abs(previous_x1 - current_x1) <= POSITION_TOLERANCE,
        ]
    )


def _is_repeated_header_row(row: list, headers: list[str]) -> bool:
    """Check whether a continuation table repeats its header row."""

    if not row:
        return False

    normalized_row = [
        str(value).strip().casefold() if value is not None else ""
        for value in row
    ]
    normalized_headers = [
        str(header).strip().casefold()
        for header in headers
    ]

    return normalized_row == normalized_headers


def _format_table(
    rows: list[list],
    headers: list[str],
    skip_first_row: bool = False,
) -> str:
    """Convert table rows into readable header-aware text."""

    if not rows:
        return ""

    data_rows = rows[1:] if skip_first_row else rows
    table_lines = []

    for row in data_rows:
        fields = []

        for index, value in enumerate(row):
            header = (
                headers[index]
                if index < len(headers)
                else f"Column {index + 1}"
            )

            value = str(value).strip() if value is not None else ""
            value = clean_text(value)

            fields.append(f"{header}: {value or '[blank]'}")

        if fields:
            table_lines.append(preprocess_text("\n".join(fields)))

    return "\n\n".join(table_lines)


def _extract_page_text_without_tables(
    page: pymupdf.Page,
    table_bboxes: list[tuple],
) -> str:
    """Extract regular page text while excluding detected table regions."""

    text_lines = []
    page_data = page.get_text("dict")

    for block in page_data["blocks"]:
        if "lines" not in block:
            continue

        for line in block["lines"]:
            line_bbox = pymupdf.Rect(line["bbox"])

            # Exclude lines whose center falls inside a table region.
            line_center = line_bbox.tl + (line_bbox.br - line_bbox.tl) * 0.5

            if any(
                pymupdf.Rect(bbox).contains(line_center)
                for bbox in table_bboxes
            ):
                continue

            line_text = "".join(
                span["text"] for span in line["spans"]
            ).strip()

            if line_text:
                text_lines.append(clean_text(line_text))

    return preprocess_text("\n".join(text_lines))

def extract_tables(
    page: pymupdf.Page,
    previous_context: TableContext | None = None,
) -> tuple[list[str], TableContext | None, list[tuple]]:
    """Extract structured tables and retain continuation context."""

    structured_tables = []
    detected_tables = page.find_tables().tables
    table_bboxes = [table.bbox for table in detected_tables]

    if not detected_tables:
        return structured_tables, previous_context, table_bboxes

    current_context = None

    for table_index, table in enumerate(detected_tables):
        rows = table.extract()

        if not rows:
            continue

        is_continuation = (
            table_index == 0
            and _is_table_continuation(previous_context, table, page)
        )

        if is_continuation:
            headers = previous_context.headers
            skip_first_row = _is_repeated_header_row(rows[0], headers)

        elif table.header.external and table.header.names:
            headers = _normalize_headers(table.header.names)
            skip_first_row = False

        else:
            headers = _normalize_headers(rows[0])
            skip_first_row = True

        table_text = _format_table(
            rows=rows,
            headers=headers,
            skip_first_row=skip_first_row,
        )

        if table_text:
            structured_tables.append(table_text)

        current_context = TableContext(
            headers=headers,
            bbox=table.bbox,
            column_count=table.col_count,
            page_height=page.rect.height,
            page_number=page.number + 1,
        )

    return (
        structured_tables,
        current_context or previous_context,
        table_bboxes,
    )


def load_pdf(file_path: str | Path) -> list[Document]:
    """Load one PDF into page-text and structured-table Documents."""

    pdf_path = Path(file_path)

    if not pdf_path.is_file():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    if pdf_path.suffix.lower() != ".pdf":
        raise ValueError(f"Invalid PDF file: {pdf_path}")

    category = DOCUMENT_CATEGORIES.get(pdf_path.name)

    if category is None:
        raise ValueError(f"No category mapping found for: {pdf_path.name}")

    documents = []
    previous_table_context = None

    try:
        with pymupdf.open(pdf_path) as pdf:
            if pdf.page_count == 0:
                raise ValueError(
                    f"PDF contains no pages: {pdf_path.name}"
                )

            for page_number, page in enumerate(pdf, start=1):
                tables, previous_table_context, table_bboxes = extract_tables(
                    page,
                    previous_table_context,
                )

                page_text = _extract_page_text_without_tables(
                    page,
                    table_bboxes,
                )

                if page_text:
                    documents.append(
                        Document(
                            page_content=page_text,
                            metadata={
                                "source": pdf_path.name,
                                "page": page_number,
                                "category": category,
                                "content_type": "text",
                            },
                        )
                    )

                for table_index, table_text in enumerate(tables, start=1):
                    documents.append(
                        Document(
                            page_content=table_text,
                            metadata={
                                "source": pdf_path.name,
                                "page": page_number,
                                "category": category,
                                "content_type": "table",
                                "table_index": table_index,
                            },
                        )
                    )

    except (FileNotFoundError, ValueError):
        raise
    except Exception as exc:
        raise RuntimeError(
            f"Failed to process {pdf_path.name}"
        ) from exc

    return documents


def load_all_pdfs(
    data_directory: str | Path = DATA_DIRECTORY,
) -> list[Document]:
    """Load all six financial PDFs into LangChain Documents."""

    data_path = Path(data_directory)

    if not data_path.is_dir():
        raise FileNotFoundError(
            f"Knowledge base directory not found: {data_path}"
        )

    all_documents = []

    for filename in DOCUMENT_CATEGORIES:
        pdf_path = data_path / filename

        if not pdf_path.is_file():
            raise FileNotFoundError(
                f"Required document missing: {filename}"
            )

        all_documents.extend(load_pdf(pdf_path))

    return all_documents
