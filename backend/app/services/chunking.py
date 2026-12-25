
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

_SECTION_PATTERN = re.compile(
    r"^Section\s+\d+\s*:\s*(.+?)\s*$",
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

_POLICY_PATTERN = re.compile(
    r"\b(?:Policy\s+)?Section\s+\d+(?:\.\d+)*\b"
    r"|\bClause\s+[A-Z]{2,}(?:-[A-Z0-9]+)+\b",
    re.IGNORECASE,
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


def _extract_policy_reference(text: str) -> str | None:
    """Extract policy section or clause references, excluding headings."""
    content = re.sub(
        r"^Section\s+\d+\s*:\s*.*$",
        "",
        text,
        flags=re.IGNORECASE | re.MULTILINE,
    )

    matches = _POLICY_PATTERN.findall(content)

    return matches[0] if matches else None

def _split_sections(text: str) -> list[tuple[str, str | None, int]]:
    """
    Split text at explicit Section headings.

    Returns content, section title, and original character offset.
    """
    matches = list(_SECTION_PATTERN.finditer(text))

    if not matches:
        return [(text, None, 0)]

    segments: list[tuple[str, str | None, int]] = []

    if matches[0].start() > 0:
        preamble = text[:matches[0].start()].strip()

        if preamble:
            segments.append((preamble, None, 0))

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
                (content, match.group(1).strip(), start)
            )

    return segments


def _split_faqs(
    text: str,
    section: str | None,
    base_offset: int,
) -> list[tuple[str, str | None, str | None, int]]:
    """
    Split a section into individual FAQ records.

    Returns content, section, FAQ identifier, and original offset.
    """
    matches = list(_FAQ_PATTERN.finditer(text))

    if not matches:
        return [(text, section, None, base_offset)]

    segments: list[tuple[str, str | None, str | None, int]] = []

    # Preserve content preceding the first FAQ.
    if matches[0].start() > 0:
        preamble = text[:matches[0].start()].strip()

        if preamble:
            segments.append(
                (preamble, section, None, base_offset)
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
) -> list[Document]:
    """Recursively split one logical segment and preserve metadata."""
    segment_document = Document(
        page_content=text,
        metadata=dict(metadata),
    )

    chunks = splitter.split_documents([segment_document])

    results: list[Document] = []

    for chunk in chunks:
        chunk_metadata = dict(chunk.metadata)

        local_start = chunk_metadata.get("start_index", 0)
        chunk_metadata["start_index"] = base_offset + local_start

        results.append(
            Document(
                page_content=chunk.page_content,
                metadata=chunk_metadata,
            )
        )

    return results


def chunk_documents(
    documents: list[Document],
) -> list[Document]:
    """
    Create structure-aware chunks from preprocessed documents.

    Text documents are segmented by explicit sections and FAQ records.
    Table documents are split independently without section inference.

    Original metadata is preserved, with additional section, FAQ,
    policy reference, start index, and chunk index metadata.
    """
    if not documents:
        return []

    splitter = _build_splitter()
    all_chunks: list[Document] = []

    for document in documents:
        original_metadata = dict(document.metadata)

        if original_metadata.get("content_type") == "table":
            segments = [
                (
                    document.page_content,
                    None,
                    None,
                    0,
                )
            ]
        else:
            segments = []

            for section_text, section, section_offset in (
                _split_sections(document.page_content)
            ):
                segments.extend(
                    _split_faqs(
                        section_text,
                        section,
                        section_offset,
                    )
                )

        document_chunks: list[Document] = []

        for text, section, faq_id, offset in segments:
            if not text.strip():
                continue

            metadata = dict(original_metadata)

            if section:
                metadata["section"] = section

            if faq_id:
                metadata["faq_id"] = faq_id

            policy_reference = _extract_policy_reference(text)

            if policy_reference:
                metadata["policy_reference"] = policy_reference

            document_chunks.extend(
                _split_segment(
                    text=text,
                    metadata=metadata,
                    base_offset=offset,
                    splitter=splitter,
                )
            )

        for chunk_index, chunk in enumerate(document_chunks):
            chunk.metadata["chunk_index"] = chunk_index
            all_chunks.append(chunk)

    return all_chunks
