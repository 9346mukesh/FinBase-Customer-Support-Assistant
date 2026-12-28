
import re

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


CHUNK_SIZE = 700
CHUNK_OVERLAP = 100

SEPARATORS = [
    "\n\n",
    "\n",
    ". ",
    "? ",
    "! ",
    "; ",
    " ",
    "",
]

_SECTION_IDENTIFIER = r"(?:\d+(?:\.\d+)*|[A-Z]{2,}(?:-[A-Z0-9]+)+)"

_SECTION_PATTERN = re.compile(
    rf"^Section\s+{_SECTION_IDENTIFIER}\s*:\s*(.+?)\s*$",
    re.IGNORECASE | re.MULTILINE,
)

_SECTION_HEADING_LINE_PATTERN = re.compile(
    rf"^Section\s+{_SECTION_IDENTIFIER}\s*:\s*.*$",
    re.IGNORECASE | re.MULTILINE,
)

_TOC_ENTRY_PATTERN = re.compile(
    r"^\s*•\s*\[Section[^\]]*\]\(#section-\d+\)\s*$",
    re.IGNORECASE | re.MULTILINE,
)

_FAQ_PATTERN = re.compile(
    r"^Q\d{3}\s*:",
    re.IGNORECASE | re.MULTILINE,
)

_FAQ_ID_PATTERN = re.compile(
    r"^(Q\d{3})\s*:",
    re.IGNORECASE,
)

_FAQ_QUESTION_PATTERN = re.compile(
    r"^Q\d{3}\s*:\s*(.+?)\s*$",
    re.IGNORECASE | re.MULTILINE,
)

_SECTION_REFERENCE_PATTERN = re.compile(
    rf"\b(?:Policy\s+)?Section\s+{_SECTION_IDENTIFIER}\b",
    re.IGNORECASE,
)

_CLAUSE_REFERENCE_PATTERN = re.compile(
    r"\bClause\s+([A-Z0-9]+(?:[-.][A-Z0-9]+)*)\b",
    re.IGNORECASE,
)

_TITLE_MARKERS = (
    "document code:",
    "issuing authority:",
    "effective date:",
)


def _build_splitter() -> RecursiveCharacterTextSplitter:
    """Create the configured recursive text splitter."""
    return RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=SEPARATORS,
        length_function=len,
        add_start_index=True,
    )


def _unique_matches(matches: list[str]) -> list[str]:
    """Return matches in order, ignoring spacing and case differences."""
    unique: list[str] = []
    seen: set[str] = set()

    for match in matches:
        normalized = re.sub(r"\s+", " ", match).strip()
        key = normalized.casefold()

        if key in seen:
            continue

        seen.add(key)
        unique.append(normalized)

    return unique


def _extract_policy_reference(text: str) -> str | None:
    """Extract one in-chunk section reference, excluding the heading line.

    A chunk that mentions several sections does not receive a single
    policy reference, because that value would cite the wrong section.
    Clause identifiers are stored separately.
    """
    content = _SECTION_HEADING_LINE_PATTERN.sub("", text)
    matches = _unique_matches(_SECTION_REFERENCE_PATTERN.findall(content))

    if len(matches) == 1:
        return matches[0]

    return None


def _extract_clause_reference(text: str) -> str | None:
    """Extract one clause identifier, including dotted forms such as 7.4."""
    content = _SECTION_HEADING_LINE_PATTERN.sub("", text)
    matches = _unique_matches(
        [
            match.upper()
            for match in _CLAUSE_REFERENCE_PATTERN.findall(content)
        ]
    )

    if len(matches) == 1:
        return matches[0]

    return None


def _document_role(
    text: str,
    metadata: dict,
    section: str | None,
) -> str:
    """Classify cover pages and tables of contents as non-evidence."""
    folded = text.casefold()

    if "table of contents" in folded:
        return "toc"

    if (
        metadata.get("page") == 1
        and not section
        and any(marker in folded for marker in _TITLE_MARKERS)
    ):
        return "title"

    return "evidence"


def _normalize_chunk_text(text: str) -> str:
    """Normalize chunk text for exact duplicate detection."""
    return " ".join(text.split()).casefold()


def _get_chunk_pages(chunk: Document) -> list[str]:
    """Return page labels already recorded on a chunk, if any."""
    raw_pages = chunk.metadata.get("pages")

    if isinstance(raw_pages, list):
        pages = [
            str(page)
            for page in raw_pages
            if page is not None and str(page).strip()
        ]

        if pages:
            return pages

    page = chunk.metadata.get("page")

    if isinstance(page, int):
        return [str(page)]

    return []


def _deduplicate_chunks(chunks: list[Document]) -> list[Document]:
    """Keep one copy of identical source content and record every page."""
    grouped: dict[tuple, Document] = {}
    order: list[tuple] = []

    for chunk in chunks:
        source = str(chunk.metadata.get("source", ""))
        key = (
            source,
            chunk.metadata.get("content_type"),
            _normalize_chunk_text(chunk.page_content),
        )
        page_labels = _get_chunk_pages(chunk)

        if key not in grouped:
            chunk.metadata["pages"] = list(page_labels)
            grouped[key] = chunk
            order.append(key)
            continue

        pages = grouped[key].metadata.setdefault("pages", [])

        for page_label in page_labels:
            if page_label not in pages:
                pages.append(page_label)

    return [grouped[key] for key in order]


def _strip_table_of_contents(text: str) -> str:
    """Remove linked table-of-contents entries from document text."""
    if "table of contents" not in text.casefold():
        return text

    cleaned = re.sub(
        r"^\s*Table of Contents\s*$",
        "",
        text,
        flags=re.IGNORECASE | re.MULTILINE,
    )
    cleaned = _TOC_ENTRY_PATTERN.sub("", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)

    return cleaned.strip()


def _split_sections(
    text: str,
    inherited_section: str | None = None,
) -> list[tuple[str, str | None, int, bool]]:
    """
    Split text at explicit Section headings.

    Returns content, section title, original character offset, and
    whether the segment starts with an explicit section heading.
    """
    matches = list(_SECTION_PATTERN.finditer(text))

    if not matches:
        return [(text, inherited_section, 0, False)]

    segments: list[tuple[str, str | None, int, bool]] = []

    if matches[0].start() > 0:
        preamble = text[:matches[0].start()].strip()

        if preamble:
            segments.append((preamble, inherited_section, 0, False))

    for index, match in enumerate(matches):
        start = match.start()
        end = (
            matches[index + 1].start()
            if index + 1 < len(matches)
            else len(text)
        )

        content = text[start:end].strip()

        if content:
            segments.append(
                (content, match.group(1).strip(), start, True)
            )

    return segments


def _split_faqs(
    text: str,
    section: str | None,
    base_offset: int,
    inherited_faq_id: str | None = None,
) -> list[tuple[str, str | None, str | None, int]]:
    """
    Split a section into individual FAQ records.

    Returns content, section, FAQ identifier, and original offset.
    Content preceding the first FAQ on a continued page retains the
    previous page's FAQ identifier.
    """
    matches = list(_FAQ_PATTERN.finditer(text))

    if not matches:
        return [(text, section, inherited_faq_id, base_offset)]

    segments: list[tuple[str, str | None, str | None, int]] = []

    # Preserve content preceding the first FAQ.
    if matches[0].start() > 0:
        preamble = text[:matches[0].start()].strip()

        if preamble:
            segments.append(
                (preamble, section, inherited_faq_id, base_offset)
            )

    for index, match in enumerate(matches):
        start = match.start()
        end = (
            matches[index + 1].start()
            if index + 1 < len(matches)
            else len(text)
        )

        content = text[start:end].strip()
        faq_id_match = _FAQ_ID_PATTERN.match(content)

        if content and faq_id_match:
            segments.append(
                (
                    content,
                    section,
                    faq_id_match.group(1).upper(),
                    base_offset + start,
                )
            )

    return segments


def _split_segment(
    text: str,
    metadata: dict,
    base_offset: int,
    splitter: RecursiveCharacterTextSplitter,
    context_prefix: str | None = None,
) -> list[Document]:
    """Split one logical segment and prepend inherited context safely.

    The prefix is included in every resulting chunk so embeddings retain the
    section/FAQ context even when the original heading is on an earlier page.
    Chunk size is reduced by the prefix length to keep final chunks within the
    configured maximum. Character offsets continue to refer to original text.
    """
    active_splitter = splitter

    if context_prefix:
        prefix_length = len(context_prefix) + 1
        available_size = CHUNK_SIZE - prefix_length

        if available_size <= 0:
            raise ValueError(
                "Inherited context is too long for the configured chunk size"
            )

        active_splitter = RecursiveCharacterTextSplitter(
            chunk_size=available_size,
            chunk_overlap=min(CHUNK_OVERLAP, available_size - 1),
            separators=SEPARATORS,
            length_function=len,
            add_start_index=True,
        )

    segment_document = Document(
        page_content=text,
        metadata=dict(metadata),
    )

    chunks = active_splitter.split_documents([segment_document])

    results: list[Document] = []

    for chunk in chunks:
        chunk_metadata = dict(chunk.metadata)
        # The text splitter numbers splits globally across segments;
        # chunk_documents assigns sequential per-source indices instead.
        chunk_metadata.pop("chunk_index", None)
        chunk_metadata.pop("policy_reference", None)

        local_start = chunk_metadata.get("start_index", 0)
        chunk_metadata["start_index"] = base_offset + local_start

        chunk_text = chunk.page_content

        if context_prefix:
            chunk_text = f"{context_prefix}\n{chunk_text}"

        policy_reference = _extract_policy_reference(chunk_text)

        if policy_reference:
            chunk_metadata["policy_reference"] = policy_reference

        clause_reference = _extract_clause_reference(chunk_text)

        if clause_reference:
            chunk_metadata["clause_reference"] = clause_reference

        results.append(
            Document(
                page_content=chunk_text,
                metadata=chunk_metadata,
            )
        )

    return results


def chunk_documents(
    documents: list[Document],
) -> list[Document]:
    """Create structure-aware chunks while carrying context across pages.

    Documents must be supplied in PDF reading order. Context is tracked per
    source PDF, allowing a section or FAQ that continues on the next page to
    retain its heading/question in both metadata and embedded chunk text.
    Table documents remain independent and are never assigned inferred section
    or FAQ metadata.
    """
    if not documents:
        return []

    splitter = _build_splitter()
    all_chunks: list[Document] = []
    page_context: dict[str, dict[str, str | None]] = {}

    def build_chunks(
        text: str,
        original_metadata: dict,
        section: str | None,
        faq_id: str | None,
        offset: int,
        context_prefix: str | None,
        pages: list[str] | None = None,
    ) -> list[Document]:
        """Build chunks for one logical segment."""
        if not text.strip():
            return []

        metadata = dict(original_metadata)
        role = _document_role(text, original_metadata, section)

        if role != "evidence":
            return []

        if section:
            metadata["section"] = section

        if faq_id:
            metadata["faq_id"] = faq_id

        metadata["document_role"] = role

        if pages and len(pages) > 1:
            metadata["pages"] = list(pages)

        return _split_segment(
            text=text,
            metadata=metadata,
            base_offset=offset,
            splitter=splitter,
            context_prefix=context_prefix,
        )

    pending_faq: dict | None = None
    pending_source: str | None = None

    def flush_pending_faq() -> None:
        """Emit a pending FAQ once its cross-page continuation ends."""
        nonlocal pending_faq

        if pending_faq is None:
            return

        all_chunks.extend(
            build_chunks(
                text=pending_faq["text"],
                original_metadata=pending_faq["metadata"],
                section=pending_faq["section"],
                faq_id=pending_faq["faq_id"],
                offset=pending_faq["offset"],
                context_prefix=pending_faq["context_prefix"],
                pages=pending_faq["pages"],
            )
        )
        pending_faq = None

    for document in documents:
        original_metadata = dict(document.metadata)
        source_key = str(original_metadata.get("source", ""))

        if pending_source is not None and pending_source != source_key:
            flush_pending_faq()

        pending_source = source_key

        if original_metadata.get("content_type") == "table":
            all_chunks.extend(
                build_chunks(
                    text=document.page_content,
                    original_metadata=original_metadata,
                    section=None,
                    faq_id=None,
                    offset=0,
                    context_prefix=None,
                )
            )
            continue

        state = page_context.setdefault(
            source_key,
            {
                "section": None,
                "faq_id": None,
                "faq_question": None,
            },
        )

        text = _strip_table_of_contents(document.page_content)
        segments: list[tuple[str, str | None, str | None, int, str | None]] = []

        for section_text, section, section_offset, has_heading in _split_sections(
            text,
            state["section"],
        ):
            if has_heading:
                # A new explicit section terminates any previous FAQ.
                state["section"] = section
                state["faq_id"] = None
                state["faq_question"] = None

            inherited_section = (
                not has_heading and bool(section)
            )

            faq_segments = _split_faqs(
                section_text,
                section,
                section_offset,
                inherited_faq_id=state["faq_id"],
            )

            for faq_text, faq_section, faq_id, offset in faq_segments:
                starts_new_faq = bool(
                    _FAQ_ID_PATTERN.match(faq_text.lstrip())
                )

                if starts_new_faq and faq_id:
                    state["faq_id"] = faq_id
                    question_match = _FAQ_QUESTION_PATTERN.search(faq_text)
                    state["faq_question"] = (
                        question_match.group(1).strip()
                        if question_match
                        else None
                    )

                # A page continuation has no explicit section heading.
                # Include the inherited heading in the actual chunk text,
                # not only in metadata, so the embedding retains context.
                context_parts: list[str] = []

                if (
                    inherited_section
                    and faq_section
                    and not starts_new_faq
                ):
                    context_parts.append(
                        f"Section context: {faq_section}"
                    )

                # Content before the next FAQ may continue the previous
                # FAQ. Preserve its original question for retrieval.
                is_faq_continuation = bool(
                    faq_id
                    and faq_id == state["faq_id"]
                    and not starts_new_faq
                    and state["faq_question"]
                )

                if is_faq_continuation:
                    context_parts.append(
                        f"FAQ context: {faq_id}: {state['faq_question']}"
                    )

                context_prefix = (
                    "\n".join(context_parts) if context_parts else None
                )

                segments.append(
                    (
                        faq_text,
                        faq_section,
                        faq_id,
                        offset,
                        context_prefix,
                    )
                )

        page_label = (
            str(original_metadata["page"])
            if isinstance(original_metadata.get("page"), int)
            else None
        )

        for text, section, faq_id, offset, context_prefix in segments:
            if not text.strip():
                continue

            is_continuation = bool(
                pending_faq is not None
                and faq_id
                and faq_id == pending_faq["faq_id"]
                and not _FAQ_ID_PATTERN.match(text.lstrip())
            )

            if is_continuation:
                pending_faq["text"] = (
                    f"{pending_faq['text']}\n{text}"
                )
                if page_label and page_label not in pending_faq["pages"]:
                    pending_faq["pages"].append(page_label)
                continue

            flush_pending_faq()

            if faq_id:
                pending_faq = {
                    "text": text,
                    "metadata": original_metadata,
                    "section": section,
                    "faq_id": faq_id,
                    "offset": offset,
                    "context_prefix": context_prefix,
                    "pages": [page_label] if page_label else [],
                }
            else:
                all_chunks.extend(
                    build_chunks(
                        text=text,
                        original_metadata=original_metadata,
                        section=section,
                        faq_id=None,
                        offset=offset,
                        context_prefix=context_prefix,
                    )
                )

    flush_pending_faq()

    deduplicated_chunks = _deduplicate_chunks(all_chunks)

    source_chunk_indices: dict[str, int] = {}

    for chunk in deduplicated_chunks:
        source = str(chunk.metadata.get("source", ""))

        chunk_index = source_chunk_indices.get(source, 0)

        chunk.metadata["chunk_index"] = chunk_index

        source_chunk_indices[source] = chunk_index + 1

    return deduplicated_chunks
